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

    # ---- persistence ------------------------------------------------------
    def save(self, path: str, template_path: Optional[str] = None) -> None:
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
        }
        if self.template is not None and template_path:
            cv2.imwrite(template_path, self.template)
            data["template_file"] = template_path
        with open(path, "w") as f:
            yaml.safe_dump(data, f, sort_keys=False)

    @classmethod
    def load(cls, path: str) -> "Calibration":
        with open(path) as f:
            d = yaml.safe_load(f)
        template = None
        if d.get("template_file"):
            template = cv2.imread(d["template_file"], cv2.IMREAD_GRAYSCALE)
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
                 offset=(0.0, 0.0)) -> Reading:
    """Locate the pointer and convert to force. Never raises on a bad
    image; check `contrast` to decide whether to trust the result."""
    off = np.asarray(offset, dtype=float)
    p0 = np.asarray(cal.p0, dtype=float) + off
    p1 = np.asarray(cal.p1, dtype=float) + off
    ts, prof = redness_profile(image_bgr, p0, p1, cal.half_width_px)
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
                 reading: Optional[Reading], ok: bool) -> np.ndarray:
    """Annotated copy of the image for a debug view / topic."""
    out = image_bgr.copy()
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
