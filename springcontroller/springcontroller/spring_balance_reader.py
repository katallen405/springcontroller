#!/usr/bin/env python3
"""
spring_balance_reader.py

ROS 2 node that reads an analog linear spring balance through a webcam
and publishes the force it shows. See spring_balance_vision.py for the
image method; calibrate first with `ros2 run springcontroller
spring_balance_calibrate` (click the zero tick and the full-scale tick).

Input
-----
Either opens a V4L2 camera directly with OpenCV (default, `device`), or,
if `image_topic` is set, subscribes to sensor_msgs/Image from an existing
camera driver (e.g. v4l2_camera) so the camera can be shared.

Publications (relative to the node name, default /spring_balance/...)
------------
~/force        std_msgs/Float64           force in calibration units (N)
~/wrench       geometry_msgs/WrenchStamped  same value in wrench.force.z,
                                          stamped with the frame's capture
                                          time -- use this when bagging
~/debug_image  sensor_msgs/Image          annotated crop around the
                                          balance (only built while
                                          someone is subscribed)

Services
--------
~/tare         std_srvs/Trigger           with nothing hanging on the
                                          balance: make the current reading
                                          0 and save that offset to the
                                          calibration file

Frames where the pointer is not found (redness contrast below
`min_contrast`, e.g. a hand in front of the scale) are dropped rather
than published. The log shows one warning when the pointer is lost,
a reminder every 2 s while it stays lost, and one info message when it
is found again (gap length and frames dropped). The median window is
cleared on recovery so pre-gap readings don't bleed into new ones.

Parameters
----------
calibration_file  str    ~/.ros/spring_balance.yaml
device            str    "0"    (index or /dev/videoN path)
width, height     int    1920, 1080
image_topic       str    ""     (non-empty: subscribe instead of capturing)
min_contrast      float  25.0
median_window     int    5      (frames; 1 disables smoothing)
significant_figures int  3      (published force is rounded to this many
                                 significant figures; 0 disables rounding)
tracking          str    "features"  how to follow the balance as it moves:
                         "features" -- find the face every frame (SIFT +
                           RANSAC affine): any position, tilt, distance, a
                           little twist. Needs a calibration made with this
                           version (it saves *_reference.png).
                         "template" -- small sideways shifts only (old).
                         "off"      -- balance must not move.
frame_id          str    "spring_balance"
debug_full_frame  bool   false  (debug image of the whole frame, not a crop)
"""

import os
import threading
import time
from collections import deque

import numpy as np
import rclpy
import yaml
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float64
from geometry_msgs.msg import WrenchStamped
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger

import cv2
from cv_bridge import CvBridge

from springcontroller.spring_balance_vision import (
    Calibration, FeatureTracker, Tracker, read_balance, draw_overlay,
    round_sig, template_box)

DEFAULT_CAL = os.path.expanduser("~/.ros/spring_balance.yaml")


class SpringBalanceReader(Node):

    def __init__(self):
        super().__init__("spring_balance")
        self.declare_parameter("calibration_file", DEFAULT_CAL)
        self.declare_parameter("device", "0")
        self.declare_parameter("width", 1920)
        self.declare_parameter("height", 1080)
        self.declare_parameter("image_topic", "")
        self.declare_parameter("min_contrast", 25.0)
        self.declare_parameter("median_window", 5)
        self.declare_parameter("significant_figures", 3)
        self.declare_parameter("tracking", "features")
        self.declare_parameter("frame_id", "spring_balance")
        self.declare_parameter("debug_full_frame", False)

        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        cal_path = gp("calibration_file")
        if not os.path.exists(cal_path):
            raise RuntimeError(
                f"No calibration at {cal_path}. Run: ros2 run springcontroller "
                "spring_balance_calibrate")
        self.cal = Calibration.load(cal_path)
        self.cal_path = cal_path
        mode = str(gp("tracking")).lower()
        if mode not in ("features", "template", "off"):
            raise RuntimeError(f"tracking must be features|template|off, "
                               f"not {mode!r}")
        if mode == "features" and self.cal.reference is None:
            self.get_logger().warn(
                "Calibration has no reference image (made before feature "
                "tracking); using template tracking, which only follows "
                "small sideways shifts. Recalibrate to track the balance "
                "as it moves.")
            mode = "template"
        self.tracker = {"features": FeatureTracker, "template": Tracker,
                        "off": lambda cal: None}[mode](self.cal)
        self.tracking_mode = mode
        self.min_contrast = float(gp("min_contrast"))
        self.window = deque(maxlen=max(1, int(gp("median_window"))))
        self.sig_figs = int(gp("significant_figures"))
        self.frame_id = gp("frame_id")
        self.debug_full = bool(gp("debug_full_frame"))
        self.bridge = CvBridge()
        self._lost_since = None   # monotonic time the pointer was lost
        self._lost_frames = 0
        self._last_lost_warn = 0.0

        self.pub_force = self.create_publisher(Float64, "~/force", 10)
        self.pub_wrench = self.create_publisher(WrenchStamped, "~/wrench", 10)
        self.pub_debug = self.create_publisher(
            Image, "~/debug_image", qos_profile_sensor_data)
        self.create_service(Trigger, "~/tare", self._on_tare)

        self.get_logger().info(
            f"Loaded calibration {cal_path}: 0 at {self.cal.p0}, "
            f"{self.cal.full_scale} {self.cal.units} at {self.cal.p1}, "
            f"zero offset {self.cal.zero_offset:+.3f} {self.cal.units}, "
            f"tracking: {self.tracking_mode}")

        self._stop = threading.Event()
        topic = gp("image_topic")
        if topic:
            self.create_subscription(Image, topic, self._on_image,
                                     qos_profile_sensor_data)
            self.get_logger().info(f"Reading frames from {topic}")
        else:
            dev = gp("device")
            dev = int(dev) if str(dev).isdigit() else dev
            self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(gp("width")))
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(gp("height")))
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open camera {dev}")
            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.get_logger().info(f"Capturing from camera {dev} at {w}x{h}")
            self._thread = threading.Thread(target=self._capture_loop,
                                            daemon=True)
            self._thread.start()

    # ---- frame sources ------------------------------------------------------
    def _capture_loop(self):
        while not self._stop.is_set() and rclpy.ok():
            ok, frame = self.cap.read()
            stamp = self.get_clock().now().to_msg()
            if not ok:
                self.get_logger().warn("Camera read failed",
                                       throttle_duration_sec=2.0)
                continue
            try:
                self._process(frame, stamp)
            except Exception as e:  # context torn down mid-publish on exit
                if self._stop.is_set() or not rclpy.ok():
                    return
                self.get_logger().error(f"Frame processing failed: {e}",
                                        throttle_duration_sec=2.0)

    def _on_image(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self._process(frame, msg.header.stamp)

    # ---- processing -----------------------------------------------------------
    def _process(self, frame, stamp):
        if (self.cal.image_size
                and tuple(frame.shape[1::-1]) != tuple(self.cal.image_size)):
            self.get_logger().error(
                f"Frame size {frame.shape[1::-1]} != calibration size "
                f"{tuple(self.cal.image_size)}; recalibrate or set "
                "width/height", throttle_duration_sec=5.0)
            return
        affine, r = None, None
        if isinstance(self.tracker, FeatureTracker):
            affine = self.tracker.update(frame)
            if affine is not None:
                r = read_balance(frame, self.cal, affine=affine)
            why = ("balance not found in the image (moving fast, blocked, "
                   "or out of view?)")
        else:
            offset = (self.tracker.update(frame) if self.tracker
                      else (0.0, 0.0))
            r = read_balance(frame, self.cal, offset)
        if r is not None:
            why = (f"pointer not found (contrast {r.contrast:.1f} < "
                   f"{self.min_contrast}); is the scale blocked?")
        ok = r is not None and r.contrast >= self.min_contrast
        if ok:
            if self._lost_since is not None:
                # Drop pre-gap readings so the median reflects the balance
                # as it is now, not as it was before the pointer vanished.
                self.window.clear()
                gap = time.monotonic() - self._lost_since
                self.get_logger().info(
                    f"Pointer found again after {gap:.1f} s "
                    f"({self._lost_frames} frames dropped); reading "
                    f"{round_sig(r.force, self.sig_figs)} {self.cal.units} "
                    f"(contrast {r.contrast:.1f})")
                self._lost_since = None
                self._lost_frames = 0
            self.window.append(r.raw_force)
            force = round_sig(
                float(np.median(self.window)) - self.cal.zero_offset,
                self.sig_figs)
            self.pub_force.publish(Float64(data=force))
            w = WrenchStamped()
            w.header.stamp = stamp
            w.header.frame_id = self.frame_id
            w.wrench.force.z = force
            self.pub_wrench.publish(w)
        else:
            self._lost_frames += 1
            now = time.monotonic()
            if self._lost_since is None:
                self._lost_since = self._last_lost_warn = now
                self.get_logger().warn(
                    f"Lost: {why}. Not publishing until it is found again.")
            elif now - self._last_lost_warn >= 2.0:
                # Timed by hand rather than throttle_duration_sec, whose
                # clock starts at its own first call, not at the loss.
                self._last_lost_warn = now
                self.get_logger().warn(
                    f"Still lost after {now - self._lost_since:.1f} s: {why}")

        if self.pub_debug.get_subscription_count() > 0:
            img = draw_overlay(frame, self.cal, r, ok, affine)
            if r is None:
                cv2.putText(img, "balance not found", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                img = cv2.resize(img, None, fx=0.5, fy=0.5)
            elif not self.debug_full:
                margin = int(120 * (affine.scale if affine else 1.0))
                x0, y0, x1, y1 = template_box(r.p0, r.p1, img.shape, margin)
                img = img[y0:y1, x0:x1]
            msg = self.bridge.cv2_to_imgmsg(np.ascontiguousarray(img), "bgr8")
            msg.header.stamp = stamp
            msg.header.frame_id = self.frame_id
            self.pub_debug.publish(msg)

    def _on_tare(self, request, response):
        """Zero the reading: offset = current median raw force."""
        if not self.window or self._lost_since is not None:
            response.success = False
            response.message = "pointer not currently found; nothing to tare"
            return response
        offset = float(np.median(self.window))
        self.cal.zero_offset = offset
        try:
            with open(self.cal_path) as f:
                data = yaml.safe_load(f)
            data["zero_offset"] = offset
            with open(self.cal_path, "w") as f:
                yaml.safe_dump(data, f, sort_keys=False)
            saved = f"saved to {self.cal_path}"
        except OSError as e:
            saved = f"NOT saved ({e}); applies until restart"
        response.success = True
        response.message = (f"zero offset {offset:+.3f} {self.cal.units}, "
                            f"{saved}")
        self.get_logger().info(f"Tared: {response.message}")
        return response

    def destroy_node(self):
        self._stop.set()
        if hasattr(self, "cap"):
            self._thread.join(timeout=1.0)
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SpringBalanceReader()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
