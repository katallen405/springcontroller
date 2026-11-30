"""
spring_balance_vision.py

Pure OpenCV/numpy code (no ROS) for reading a linear (tubular / flat-face)
analog spring balance from a camera image. Used by spring_balance_reader
(the ROS node) and spring_balance_calibrate (the click-to-calibrate tool).

Method
------
The balance's pointer is a red tab (a strip of red tape on the indicator
works well) sliding along a slot
between the zero tick and the full-scale tick. Rather than OCR the
markings, calibration records two image points -- the zero tick (p0) and
the full-scale tick (p1) -- and at run time we:

1. (optional) Track the balance body: template-match a patch around the
   p0..p1 segment, captured at calibration, inside a search window around
   its last position, and translate p0/p1 by the match offset. This keeps
   the reading valid if the balance swings or the gripper holding it
   moves a little.
2. Resample a narrow strip along p0 -> p1 (extended a bit past both ends)
   with cv2.remap, so the strip's rows are positions t along the scale
   (t = 0 at zero tick, t = 1 at full scale) regardless of the scale's
   tilt in the image.
3. Score each row by "redness" = R - (G + B) / 2, averaging the top few
   pixels across the strip width so a pointer narrower than the strip
   still scores fully. The white face and black slot both score ~0; the
   pointer scores tens (old tab) to ~200 (red tape).
4. Locate the pointer as the redness-weighted centroid of the contiguous
   run of samples above half-height (midway between the background median
   and the peak) that contains the peak. A tall pointer such as red tape
   makes a flat plateau, where "the peak" would wander anywhere along it;
   the centroid is stable and sub-sample. Measured on live frames with
   ~39 px of tape: 0.018 N std for the peak vs 0.0034 N for the centroid.
5. Map t to force linearly and subtract the tare:
   F = t * full_scale - zero_offset. zero_offset absorbs the gap between
   the pointer's centre and the zero tick, so tare with nothing hanging.

Because only the fraction t along the calibrated segment matters, the
reading is unaffected by image mirroring, zoom, or the scale being tilted.
"""

import os
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import yaml

try:
    import cv2
except ImportError:  # pragma: no cover - cv2 is required at runtime
    cv2 = None


@dataclass
class Calibration:
    """Image-space calibration for one spring balance view."""

    p0: Tuple[float, float]          # (x, y) pixel of the zero tick
    p1: Tuple[float, float]          # (x, y) pixel of the full-scale tick
    full_scale: float = 5.0          # force at p1, in `units`
    units: str = "N"
    half_width_px: float = 6.0       # strip half-width across the slot
    image_size: Optional[Tuple[int, int]] = None  # (w, h) at calibration
    # Template for tracking (grayscale patch around the segment) and the
    # pixel position of its top-left corner when captured.
    template: Optional[np.ndarray] = field(default=None, repr=False)
    template_origin: Optional[Tuple[int, int]] = None
    # Force reading with nothing hanging (set by tare); subtracted.
    zero_offset: float = 0.0
    # Reference image for feature tracking: grayscale crop of the face
    # around the slot at calibration, and its top-left pixel in the frame.
    reference: Optional[np.ndarray] = field(default=None, repr=False)
    reference_origin: Optional[Tuple[int, int]] = None

    # ---- persistence ------------------------------------------------------
    def save(self, path: str, template_path: Optional[str] = None,
             reference_path: Optional[str] = None) -> None:
        data = {
            "p0": [float(v) for v in self.p0],
            "p1": [float(v) for v in self.p1],
            "full_scale": float(self.full_scale),
            "units": self.units,
            "half_width_px": float(self.half_width_px),
            "zero_offset": float(self.zero_offset),
            "image_size": list(self.image_size) if self.image_size else None,
            "template_origin": (list(self.template_origin)
                                if self.template_origin else None),
            "template_file": None,
            "reference_origin": (list(self.reference_origin)
                                 if self.reference_origin else None),
            "reference_file": None,
        }
        if self.template is not None and template_path:
            cv2.imwrite(template_path, self.template)
            data["template_file"] = template_path
        if self.reference is not None:
            reference_path = (reference_path
                              or os.path.splitext(path)[0] + "_reference.png")
            cv2.imwrite(reference_path, self.reference)
            data["reference_file"] = reference_path
        with open(path, "w") as f:
            yaml.safe_dump(data, f, sort_keys=False)

    @classmethod
    def load(cls, path: str) -> "Calibration":
        with open(path) as f:
            d = yaml.safe_load(f)
        template = None
        if d.get("template_file"):
            template = cv2.imread(d["template_file"], cv2.IMREAD_GRAYSCALE)
        reference = None
        if d.get("reference_file"):
            reference = cv2.imread(d["reference_file"], cv2.IMREAD_GRAYSCALE)
        return cls(
            p0=tuple(d["p0"]),
            p1=tuple(d["p1"]),
            full_scale=float(d.get("full_scale", 5.0)),
            units=d.get("units", "N"),
            half_width_px=float(d.get("half_width_px", 6.0)),
            zero_offset=float(d.get("zero_offset", 0.0)),
            image_size=tuple(d["image_size"]) if d.get("image_size") else None,
            template=template,
            template_origin=(tuple(d["template_origin"])
                             if d.get("template_origin") else None),
            reference=reference,
            reference_origin=(tuple(d["reference_origin"])
                              if d.get("reference_origin") else None),
        )


def round_sig(x: float, sig: int = 3) -> float:
    """Round x to `sig` significant figures (0, nan and inf pass through).

    The camera resolves roughly 0.01-0.03 N per pixel depending on
    distance, so more digits than this on the published force would be
    noise, not information."""
    if sig <= 0 or x == 0 or not np.isfinite(x):
        return float(x)
    return float(f"{x:.{sig}g}")


def template_box(p0, p1, image_shape, margin: int = 40):
    """Axis-aligned box (x0, y0, x1, y1) around the p0..p1 segment."""
    h, w = image_shape[:2]
    xs = [p0[0], p1[0]]
    ys = [p0[1], p1[1]]
    x0 = int(max(0, min(xs) - margin))
    y0 = int(max(0, min(ys) - margin))
    x1 = int(min(w, max(xs) + margin))
    y1 = int(min(h, max(ys) + margin))
    return x0, y0, x1, y1


def capture_template(cal: Calibration, image_bgr: np.ndarray,
                     margin: int = 40) -> None:
    """Store a grayscale patch around the segment in `cal` for tracking."""
    x0, y0, x1, y1 = template_box(cal.p0, cal.p1, image_bgr.shape, margin)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    cal.template = gray[y0:y1, x0:x1].copy()
    cal.template_origin = (x0, y0)


class Tracker:
    """Translation-only template tracker for the balance body."""

    def __init__(self, cal: Calibration, search_px: int = 80,
                 min_score: float = 0.5):
        self.cal = cal
        self.search_px = search_px
        self.min_score = min_score
        self.offset = np.zeros(2)   # current (dx, dy) relative to calibration
        self.score = 1.0

    @property
    def enabled(self) -> bool:
        return (self.cal.template is not None
                and self.cal.template_origin is not None)

    def update(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return the (dx, dy) offset to apply to p0/p1 for this frame."""
        if not self.enabled:
            return self.offset
        tpl = self.cal.template
        th, tw = tpl.shape[:2]
        ox = self.cal.template_origin[0] + self.offset[0]
        oy = self.cal.template_origin[1] + self.offset[1]
        h, w = image_bgr.shape[:2]
        sx0 = int(max(0, ox - self.search_px))
        sy0 = int(max(0, oy - self.search_px))
        sx1 = int(min(w, ox + tw + self.search_px))
        sy1 = int(min(h, oy + th + self.search_px))
        if sx1 - sx0 < tw or sy1 - sy0 < th:
            self.score = 0.0
            return self.offset
        gray = cv2.cvtColor(image_bgr[sy0:sy1, sx0:sx1], cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
        _, best, _, loc = cv2.minMaxLoc(res)
        self.score = float(best)
        if best >= self.min_score:
            self.offset = np.array([sx0 + loc[0] - self.cal.template_origin[0],
                                    sy0 + loc[1] - self.cal.template_origin[1]],
                                   dtype=float)
        return self.offset


# ---- feature tracking (position, rotation, distance, twist) ----------------

# Reference region around the slot, in slot-length units: along the slot
# from FACE_A0 to FACE_A1 (0 = zero tick, 1 = full scale), and FACE_HW to
# each side. Sized for a flat-face balance whose face is ~half as wide as
# the 0..full-scale span; the slot itself (SLOT_HW) is left out because the
# pointer slides along it.
FACE_A0, FACE_A1, FACE_HW, SLOT_HW = -0.25, 1.15, 0.28, 0.04


def face_polygon(p0, p1, a0=FACE_A0, a1=FACE_A1, hw=FACE_HW) -> np.ndarray:
    """4x2 corners of the oriented rectangle around the p0 -> p1 slot."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    seg = p1 - p0
    length = float(np.linalg.norm(seg))
    nrm = np.array([-seg[1], seg[0]]) / length
    return np.array([p0 + a * seg + s * hw * length * nrm
                     for a, s in ((a0, -1), (a1, -1), (a1, 1), (a0, 1))])


def capture_reference(cal: Calibration, image_bgr: np.ndarray) -> None:
    """Store the grayscale face crop used by FeatureTracker in `cal`."""
    h, w = image_bgr.shape[:2]
    poly = face_polygon(cal.p0, cal.p1)
    x0, y0 = np.floor(poly.min(axis=0)).astype(int) - 4
    x1, y1 = np.ceil(poly.max(axis=0)).astype(int) + 4
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    cal.reference = gray[y0:y1, x0:x1].copy()
    cal.reference_origin = (int(x0), int(y0))


def _apply(A: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    return pts @ A[:, :2].T + A[:, 2]


@dataclass
class Affine:
    """Map from calibration-frame pixels to current-frame pixels."""
    A: np.ndarray          # 2x3
    inliers: int
    matches: int

    @property
    def scale(self) -> float:
        return float(np.sqrt(abs(np.linalg.det(self.A[:, :2]))))


class FeatureTracker:
    """Finds the balance face each frame with SIFT features and a RANSAC
    affine fit, so the calibrated zero/full-scale points follow the
    balance as it moves, tilts to any angle, changes distance, or twists
    a little in a cord (foreshortening). An affine map keeps ratios along
    a line, which is all the reading needs.

    Each frame searches near the last pose (fast); after a failure it
    searches the whole frame, at most every `reacquire_interval` s. When
    the face appears large, the search image is downscaled so the slot is
    about `track_px` long -- SIFT is scale invariant, and this keeps the
    cost roughly constant. Measured on a 1080p frame: 0.1-0.6 px error at
    the zero/full-scale points over 0.35-1.2x scale and any rotation,
    5-60 ms per frame."""

    def __init__(self, cal: Calibration, min_inliers: int = 12,
                 ratio: float = 0.75, track_px: float = 300.0,
                 reacquire_interval: float = 0.3,
                 max_anisotropy: float = 2.5):
        self.cal = cal
        self.min_inliers = min_inliers
        self.ratio = ratio
        self.track_px = track_px
        self.reacquire_interval = reacquire_interval
        self.max_anisotropy = max_anisotropy
        self.sift = cv2.SIFT_create(contrastThreshold=0.01)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.pose: Optional[Affine] = None   # last good pose
        self.last_full_search = -1e9
        self.status = "not started"
        self.kp_ref = None
        self.des_ref = None
        if self.enabled:
            self._build_reference()

    @property
    def enabled(self) -> bool:
        return (self.cal.reference is not None
                and self.cal.reference_origin is not None)

    def _build_reference(self):
        ref = self.cal.reference
        ox, oy = self.cal.reference_origin
        mask = np.zeros(ref.shape[:2], np.uint8)
        off = np.array([ox, oy], dtype=float)
        cv2.fillPoly(mask, [np.int32(np.round(
            face_polygon(self.cal.p0, self.cal.p1) - off))], 255)
        cv2.fillPoly(mask, [np.int32(np.round(
            face_polygon(self.cal.p0, self.cal.p1, hw=SLOT_HW) - off))], 0)
        kp, des = self.sift.detectAndCompute(ref, mask)
        # Keypoints in full calibration-frame pixels.
        self.pts_ref = np.float32([k.pt for k in kp]) + np.float32([ox, oy])
        self.kp_ref, self.des_ref = kp, des
        # Identity pose: the balance is where it was calibrated.
        self.pose = Affine(np.hstack([np.eye(2), np.zeros((2, 1))]), 0, 0)

    def _exclude_red(self, image_bgr, kp, des):
        """Drop keypoints on strongly red pixels (the moving tape)."""
        if not kp:
            return kp, des
        b, g, r = [image_bgr[..., i].astype(np.int16) for i in range(3)]
        red = (r - (b + g) // 2) > 60
        red = cv2.dilate(red.astype(np.uint8), np.ones((9, 9), np.uint8))
        keep = [i for i, k in enumerate(kp)
                if not red[min(int(k.pt[1]), red.shape[0] - 1),
                           min(int(k.pt[0]), red.shape[1] - 1)]]
        return [kp[i] for i in keep], (des[keep] if des is not None else None)

    def _search(self, image_bgr, box, scale_hint) -> Optional[Affine]:
        h, w = image_bgr.shape[:2]
        x0, y0, x1, y1 = box
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(x1)), min(h, int(y1))
        if x1 - x0 < 32 or y1 - y0 < 32:
            return None
        roi = image_bgr[y0:y1, x0:x1]
        seg_px = scale_hint * float(np.linalg.norm(
            np.subtract(self.cal.p1, self.cal.p0)))
        k = min(1.0, self.track_px / max(seg_px, 1.0))
        if k < 1.0:
            roi = cv2.resize(roi, None, fx=k, fy=k,
                             interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        kp, des = self.sift.detectAndCompute(gray, None)
        kp, des = self._exclude_red(roi, kp, des)
        if des is None or len(kp) < 3:
            return None
        pairs = self.matcher.knnMatch(self.des_ref, des, k=2)
        good = [m for m, *rest in (p for p in pairs if len(p) == 2)
                if m.distance < self.ratio * rest[0].distance]
        if len(good) < self.min_inliers:
            return None
        src = self.pts_ref[[m.queryIdx for m in good]]
        dst = (np.float32([kp[m.trainIdx].pt for m in good]) / k
               + np.float32([x0, y0]))
        A, inl = cv2.estimateAffine2D(
            src, dst, method=cv2.RANSAC,
            ransacReprojThreshold=max(2.0, 3.0 / k), maxIters=2000,
            confidence=0.995)
        if A is None or int(inl.sum()) < self.min_inliers:
            return None
        # Sanity: no mirror flip, sensible scale, limited squash (twist).
        sv = np.linalg.svd(A[:, :2], compute_uv=False)
        if (np.linalg.det(A[:, :2]) <= 0 or sv[1] < 0.1 or sv[0] > 10
                or sv[0] / sv[1] > self.max_anisotropy):
            return None
        return Affine(A, int(inl.sum()), len(good))

    def update(self, image_bgr: np.ndarray) -> Optional[Affine]:
        """Pose for this frame, or None if the balance was not found
        (blur, occlusion, out of view). Never raises."""
        if not self.enabled:
            return None
        h, w = image_bgr.shape[:2]
        pose = None
        if self.pose is not None:
            poly = _apply(self.pose.A, face_polygon(self.cal.p0,
                                                    self.cal.p1))
            c = poly.mean(axis=0)
            half = (poly.max(axis=0) - poly.min(axis=0)) * 0.75 + 20
            pose = self._search(image_bgr, (*(c - half), *(c + half)),
                                self.pose.scale)
            self.status = "tracked" if pose else "lost near last pose"
        if pose is None:
            now = time.monotonic()
            if now - self.last_full_search >= self.reacquire_interval:
                self.last_full_search = now
                # Unknown size: assume half the calibration size so large
                # frames are downscaled; SIFT tolerates the mismatch.
                pose = self._search(image_bgr, (0, 0, w, h), 0.5)
                self.status = "reacquired" if pose else "not found"
        if pose is not None:
            self.pose = pose
        else:
            self.pose = None
        return pose


@dataclass
class Reading:
    t: float              # fraction along p0 -> p1 (0 = zero tick)
    force: float          # raw_force - zero_offset (tared)
    raw_force: float      # t * full_scale, before tare
    peak: float           # redness at the pointer (confidence-ish)
    contrast: float       # peak minus median redness along the strip
    p0: np.ndarray        # p0 actually used this frame (after tracking)
    p1: np.ndarray


def redness_profile(image_bgr: np.ndarray, p0, p1, half_width: float,
                    t_min: float = -0.1, t_max: float = 1.1,
                    samples_per_px: float = 2.0):
    """Sample a strip along p0 -> p1; return (ts, redness profile)."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    seg = p1 - p0
    length = float(np.linalg.norm(seg))
    if length < 5:
        raise ValueError("calibration segment is shorter than 5 px")
    d = seg / length
    nrm = np.array([-d[1], d[0]])
    n = max(16, int(length * (t_max - t_min) * samples_per_px))
    ts = np.linspace(t_min, t_max, n)
    hw = max(1, int(round(half_width)))
    offs = np.arange(-hw, hw + 1, dtype=float)
    pts = (p0[None, None, :] + ts[:, None, None] * seg[None, None, :]
           + offs[None, :, None] * nrm[None, None, :])
    mx = pts[..., 0].astype(np.float32)
    my = pts[..., 1].astype(np.float32)
    strip = cv2.remap(image_bgr, mx, my, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    red = strip[..., 2] - 0.5 * (strip[..., 0] + strip[..., 1])
    k = max(1, min(4, red.shape[1] // 3))
    prof = np.sort(red, axis=1)[:, -k:].mean(axis=1)
    return ts, prof


def read_balance(image_bgr: np.ndarray, cal: Calibration,
                 offset=(0.0, 0.0), affine: Optional["Affine"] = None
                 ) -> Reading:
    """Locate the pointer and convert to force. Never raises on a bad
    image; check `contrast` to decide whether to trust the result.

    `affine` (from FeatureTracker) maps the calibrated points into this
    frame; otherwise `offset` (from the translation-only Tracker) shifts
    them."""
    half_width = cal.half_width_px
    if affine is not None:
        p0, p1 = _apply(affine.A, [cal.p0, cal.p1])
        half_width = max(1.0, half_width * affine.scale)
    else:
        off = np.asarray(offset, dtype=float)
        p0 = np.asarray(cal.p0, dtype=float) + off
        p1 = np.asarray(cal.p1, dtype=float) + off
    ts, prof = redness_profile(image_bgr, p0, p1, half_width)
    t, peak, contrast = pointer_centroid(ts, prof)
    raw = t * cal.full_scale
    return Reading(t=t, force=raw - cal.zero_offset, raw_force=raw,
                   peak=peak, contrast=contrast, p0=p0, p1=p1)


def pointer_centroid(ts: np.ndarray, prof: np.ndarray):
    """(t, peak, contrast) of the pointer in a redness profile.

    t is the redness-weighted centroid of the contiguous above-half-height
    run containing the peak, so a wide pointer (a plateau) is located at
    its centre rather than wherever noise puts the maximum."""
    i = int(np.argmax(prof))
    peak = float(prof[i])
    bg = float(np.median(prof))
    contrast = peak - bg
    thr = bg + 0.5 * contrast
    a = i
    while a > 0 and prof[a - 1] >= thr:
        a -= 1
    b = i
    while b < len(prof) - 1 and prof[b + 1] >= thr:
        b += 1
    w = prof[a:b + 1] - thr
    if w.sum() <= 0:  # flat profile: no pointer; contrast will say so
        return float(ts[i]), peak, contrast
    return float((ts[a:b + 1] * w).sum() / w.sum()), peak, contrast


def draw_overlay(image_bgr: np.ndarray, cal: Calibration,
                 reading: Optional[Reading], ok: bool,
                 affine: Optional["Affine"] = None) -> np.ndarray:
    """Annotated copy of the image for a debug view / topic. With
    `affine`, also outlines the tracked face (yellow)."""
    out = image_bgr.copy()
    if affine is not None:
        poly = _apply(affine.A, face_polygon(cal.p0, cal.p1))
        cv2.polylines(out, [np.int32(np.round(poly))], True,
                      (0, 220, 255), 2)
    if reading is None:
        return out
    p0 = tuple(int(round(v)) for v in reading.p0)
    p1 = tuple(int(round(v)) for v in reading.p1)
    cv2.line(out, p0, p1, (255, 200, 0), 1)
    cv2.circle(out, p0, 4, (0, 255, 0), -1)
    cv2.circle(out, p1, 4, (0, 0, 255), -1)
    pt = reading.p0 + reading.t * (reading.p1 - reading.p0)
    pt = tuple(int(round(v)) for v in pt)
    color = (0, 255, 0) if ok else (0, 0, 255)
    cv2.drawMarker(out, pt, color, cv2.MARKER_CROSS, 24, 2)
    txt = (f"{reading.force:.2f} {cal.units}" if ok
           else f"no pointer (contrast {reading.contrast:.0f})")
    cv2.putText(out, txt, (pt[0] + 14, pt[1] + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(out, txt, (pt[0] + 14, pt[1] + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return out
