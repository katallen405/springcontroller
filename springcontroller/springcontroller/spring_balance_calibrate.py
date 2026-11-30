#!/usr/bin/env python3
"""
spring_balance_calibrate.py

Interactive calibration for spring_balance_reader. No ROS needed.

    ros2 run springcontroller spring_balance_calibrate [--device 0]
        [--full-scale 5] [--units N] [--out ~/.ros/spring_balance.yaml]

1. A live view opens. Hang/position the balance, then press SPACE to
   freeze a frame.
2. Drag a box around the balance face and press ENTER.
3. The box is shown enlarged: click the ZERO tick, then the FULL-SCALE
   tick, both on the centre line of the slot the pointer moves in.
4. A live preview shows the reading and, in yellow, the face outline it
   tracks: move the balance around to check tracking follows it. With NOTHING hanging on the
   balance, press `z` to tare (the pointer's centre becomes 0, which
   removes any offset between the red tape and the zero tick). Then
   press `s` to save, `r` to redo, `q` to quit without saving.

Headless alternative (e.g. over ssh): pass --p0 X,Y --p1 X,Y in full-frame
pixels, and optionally --image FILE instead of a camera; it then saves
without opening windows. Add --tare to zero on that frame (unloaded).
You can also tare later while the reader runs:
    ros2 service call /spring_balance/tare std_srvs/srv/Trigger

The camera must run at the same resolution here and in the reader node
(both default to 1920x1080); the reader refuses mismatched frames.
"""

import argparse
import os
import sys
from collections import deque

import cv2
import numpy as np

from springcontroller.spring_balance_vision import (
    Calibration, FeatureTracker, capture_reference, capture_template,
    read_balance, draw_overlay)

WIN = "spring balance calibration"


def open_camera(device, width, height):
    dev = int(device) if str(device).isdigit() else device
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {device}")
    for _ in range(5):  # let auto-exposure settle
        cap.read()
    return cap


def fit_to_screen(img, max_w=1280, max_h=720):
    s = min(1.0, max_w / img.shape[1], max_h / img.shape[0])
    return cv2.resize(img, None, fx=s, fy=s), s


def pick_ticks(frame):
    """ROI select, then two clicks in an enlarged crop. Returns p0, p1."""
    view, s = fit_to_screen(frame)
    x, y, w, h = cv2.selectROI(WIN, view, showCrosshair=False)
    if w == 0 or h == 0:
        return None
    x, y, w, h = [int(round(v / s)) for v in (x, y, w, h)]
    crop = frame[y:y + h, x:x + w]
    zoom = min(900 / h, 1200 / w)
    big = cv2.resize(crop, None, fx=zoom, fy=zoom,
                     interpolation=cv2.INTER_CUBIC)
    clicks = []

    def on_mouse(event, mx, my, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
            clicks.append((x + mx / zoom, y + my / zoom))

    cv2.setMouseCallback(WIN, on_mouse)
    prompts = ["click the ZERO tick (slot centre)",
               "click the FULL-SCALE tick (slot centre)"]
    while len(clicks) < 2:
        disp = big.copy()
        for c in clicks:
            cv2.circle(disp, (int((c[0] - x) * zoom), int((c[1] - y) * zoom)),
                       6, (0, 255, 0), 2)
        cv2.putText(disp, prompts[len(clicks)], (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow(WIN, disp)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            return None
    cv2.setMouseCallback(WIN, lambda *a: None)
    return clicks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--device", default="0")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--image", help="calibrate from an image file instead")
    ap.add_argument("--full-scale", type=float, default=5.0)
    ap.add_argument("--units", default="N")
    ap.add_argument("--half-width", type=float, default=6.0,
                    help="strip half-width in px across the slot")
    ap.add_argument("--p0", help="zero tick X,Y (headless)")
    ap.add_argument("--p1", help="full-scale tick X,Y (headless)")
    ap.add_argument("--tare", action="store_true",
                    help="headless: zero on this frame (nothing hanging)")
    ap.add_argument("--out", default=os.path.expanduser(
        "~/.ros/spring_balance.yaml"))
    a = ap.parse_args(argv)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tpl_path = os.path.splitext(a.out)[0] + "_template.png"

    cap = None
    if a.image:
        frame = cv2.imread(a.image)
        if frame is None:
            sys.exit(f"Could not read {a.image}")
    else:
        cap = open_camera(a.device, a.width, a.height)
        ok, frame = cap.read()
        if not ok:
            sys.exit("Camera read failed")

    def make_cal(p0, p1, img):
        cal = Calibration(p0=tuple(p0), p1=tuple(p1),
                          full_scale=a.full_scale, units=a.units,
                          half_width_px=a.half_width,
                          image_size=(img.shape[1], img.shape[0]))
        capture_template(cal, img)
        capture_reference(cal, img)
        return cal

    # ---- headless ----------------------------------------------------------
    if a.p0 and a.p1:
        p0 = [float(v) for v in a.p0.split(",")]
        p1 = [float(v) for v in a.p1.split(",")]
        cal = make_cal(p0, p1, frame)
        r = read_balance(frame, cal)
        if a.tare:
            cal.zero_offset = r.raw_force
            r = read_balance(frame, cal)
        cal.save(a.out, tpl_path)
        print(f"Saved {a.out}. Current reading {r.force:.3f} {a.units} "
              f"(contrast {r.contrast:.1f}, zero offset "
              f"{cal.zero_offset:+.3f})")
        return

    # ---- interactive -------------------------------------------------------
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    while True:
        if cap is not None:  # live view until SPACE
            while True:
                ok, frame = cap.read()
                if not ok:
                    continue
                view, _ = fit_to_screen(frame)
                cv2.putText(view, "SPACE: freeze frame   q: quit", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow(WIN, view)
                k = cv2.waitKey(1) & 0xFF
                if k == ord(" "):
                    break
                if k == ord("q"):
                    return
        clicks = pick_ticks(frame)
        if clicks is None:
            return
        cal = make_cal(clicks[0], clicks[1], frame)
        tracker = FeatureTracker(cal)
        recent = deque(maxlen=15)   # raw forces, for a steady tare
        # live preview
        while True:
            if cap is not None:
                ok, live = cap.read()
                if not ok:
                    continue
            else:
                live = frame
            pose = tracker.update(live)
            if pose is None:   # balance not found: show the whole frame
                disp, _ = fit_to_screen(live)
                cv2.putText(disp, "balance not found - hold it still",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 0, 255), 2)
                cv2.imshow(WIN, disp)
                k = cv2.waitKey(30) & 0xFF
                if k == ord("r"):
                    break
                if k == ord("q"):
                    return
                continue
            r = read_balance(live, cal, affine=pose)
            ok_read = r.contrast >= 25.0
            if ok_read:
                recent.append(r.raw_force)
            disp = draw_overlay(live, cal, r, ok_read, pose)
            x0 = int(max(0, min(r.p0[0], r.p1[0]) - 200))
            y0 = int(max(0, min(r.p0[1], r.p1[1]) - 150))
            x1 = int(min(live.shape[1], max(r.p0[0], r.p1[0]) + 200))
            y1 = int(min(live.shape[0], max(r.p0[1], r.p1[1]) + 150))
            disp, _ = fit_to_screen(
                cv2.resize(disp[y0:y1, x0:x1], None, fx=2, fy=2), 1200, 900)
            cv2.putText(disp, "z: tare (unloaded)  s: save  r: redo  q: quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255), 2)
            cv2.putText(disp, f"zero offset {cal.zero_offset:+.3f} {a.units}",
                        (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255), 2)
            cv2.imshow(WIN, disp)
            k = cv2.waitKey(30) & 0xFF
            if k == ord("z") and recent:
                cal.zero_offset = float(np.median(recent))
                print(f"Tared: zero offset {cal.zero_offset:+.3f} {a.units}")
            if k == ord("s"):
                cal.save(a.out, tpl_path)
                print(f"Saved {a.out} (+ template and reference images)")
                cv2.destroyAllWindows()
                return
            if k == ord("r"):
                break
            if k == ord("q"):
                return


if __name__ == "__main__":
    main()
