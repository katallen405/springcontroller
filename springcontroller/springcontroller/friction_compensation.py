"""Joint friction compensation (ROS-free).

The Gen2's joints keep 0.35-0.6 N*m of sliding friction in torque mode
(2026-12-01 step-test bags), about 1-3 N at the gripper: the arm stops several
cm short of a spring's anchor (friction / stiffness). This adds a feedforward
torque per joint that cancels part of it:

    moving:  scale * Fc * tanh(qdot / velocity_band)
    at rest: scale * static_assist * Fc * clip(tau_spring / assist_band, -1, 1)
             * (1 - |tanh(qdot / velocity_band)|)

The moving term follows the joint's velocity, smoothed near zero so velocity
noise doesn't flip it. The at-rest term helps a stuck joint break away in the
direction the springs are pushing it, and fades out as the joint speeds up;
with no spring pushing it's zero, so a joint at rest gets nothing.

Keep scale < 1: compensating all of it (or more) lets the arm drift and
removes the damping friction was providing (stability: docs/gen2_stability_analysis.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np


@dataclass
class FrictionCompensator:
    coulomb_nm: list = field(default_factory=list)   # per joint, N*m (sliding friction)
    scale: float = 0.6
    velocity_band_rad_s: float = 0.02
    static_assist: float = 0.5
    assist_band_nm: float = 0.5
    enabled: bool = False

    LIVE = ("enabled", "scale", "coulomb_nm", "velocity_band_rad_s", "static_assist",
            "assist_band_nm")

    def compute(self, qdot, tau_spring) -> np.ndarray:
        qdot = np.asarray(qdot, float)
        fc = np.zeros_like(qdot)
        n = min(len(self.coulomb_nm), len(qdot))
        fc[:n] = np.asarray(self.coulomb_nm[:n], float)
        if not self.enabled or self.scale == 0.0 or not np.any(fc):
            return np.zeros_like(qdot)
        move = np.tanh(qdot / self.velocity_band_rad_s)
        assist = (self.static_assist
                  * np.clip(np.asarray(tau_spring, float) / self.assist_band_nm, -1.0, 1.0)
                  * (1.0 - np.abs(move)))
        return self.scale * fc * (move + assist)

    @staticmethod
    def validate(name: str, value, n_joints: int) -> str | None:
        """Error message for a bad live value, or None."""
        if name == "enabled":
            return None if isinstance(value, bool) else "must be true/false"
        if name == "coulomb_nm":
            try:                                   # rclpy gives array.array or list
                vals = None if isinstance(value, (str, bytes)) else list(value)
            except TypeError:
                vals = None
            if (vals is None or len(vals) != n_joints
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0
                           for v in vals)):
                return f"must be {n_joints} numbers >= 0 (N*m)"
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "must be a number"
        if name in ("velocity_band_rad_s", "assist_band_nm") and value <= 0:
            return "must be > 0"
        if name == "scale" and not 0.0 <= value <= 1.0:
            return "must be in [0, 1] (above 1 the arm drives itself)"
        if name == "static_assist" and not 0.0 <= value <= 1.0:
            return "must be in [0, 1]"
        return None

    def updated(self, changes: dict) -> "FrictionCompensator":
        """A copy with `changes` applied (swap it in whole: thread-safe)."""
        kw = {f.name: getattr(self, f.name) for f in fields(self)}
        for k, v in changes.items():
            kw[k] = [float(x) for x in v] if k == "coulomb_nm" else (
                bool(v) if k == "enabled" else float(v))
        return FrictionCompensator(**kw)

    def describe(self) -> str:
        fc = ", ".join(f"{v:g}" for v in self.coulomb_nm)
        return (f"{'ON' if self.enabled else 'off'}, scale {self.scale:g}, Fc [{fc}] N*m, "
                f"velocity band {self.velocity_band_rad_s:g} rad/s, static assist "
                f"{self.static_assist:g} (band {self.assist_band_nm:g} N*m)")
