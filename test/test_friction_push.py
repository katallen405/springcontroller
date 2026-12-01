"""Pushing past friction at the pick/place spots (tools/pick_place_test.py:
creep_end, CreepWatch) against a simulated friction-bound gripper: plain
Python, no ROS. Friction from the 2026-12-01 arm tests: ~5 N to break away
(isotropic here, pessimistic for down moves), ~1.1 N while sliding."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "springcontroller" / "tools" / "pick_place_test.py"
spec = importlib.util.spec_from_file_location("pick_place_test_fp", PATH)
pp = importlib.util.module_from_spec(spec)
sys.modules["pick_place_test_fp"] = pp
spec.loader.exec_module(pp)

SPOT = np.array([-0.589, -0.233, 0.113])


def simulate(start, target=SPOT, k=60.0, b=5.0, mass=1.5, f_static=5.0, f_kinetic=1.1,
             bias=(0.0, 0.0, 0.0), tol=0.015, push_force=6.0, push_max=0.06,
             push_down=0.015, speed=0.01, timeout=12.0, after=1.5):
    """Mirror of Runner._push/creep: creep the anchor to creep_end at `speed`,
    watch at 50 Hz, on "arrived"/"away" freeze the anchor at the gripper
    (cancel -> hold_current), on running out re-aim. Returns
    (outcome, final gripper, lowest gripper z, largest creep)."""
    target = np.asarray(target, float)
    x, v = np.asarray(start, float).copy(), np.zeros(3)
    anchor = target.copy()
    dt, t = 0.001, 0.0
    lowest, largest, outcome = x[2], 0.0, None
    seg = None                                   # (from, to, t0, duration)
    watch, next_watch, pause_until = None, 0.0, 0.0

    def step_physics(anchor_vel):
        nonlocal x, v
        f = k * (anchor - x) + b * (anchor_vel - v) + np.asarray(bias)
        speed_now = np.linalg.norm(v)
        if speed_now < 1e-4 and np.linalg.norm(f) <= f_static:
            v[:] = 0.0
        else:
            dirn = v / speed_now if speed_now > 1e-4 else f / np.linalg.norm(f)
            v_new = v + (f - f_kinetic * dirn) / mass * dt
            v = np.zeros(3) if (speed_now > 1e-4 and v_new @ v < 0) else v_new
        x = x + v * dt

    while t < timeout + after:
        if outcome is None and seg is None and t >= pause_until:
            if np.linalg.norm(x - target) <= tol:
                outcome = "arrived"
            elif t > timeout:
                outcome = "timeout"
            else:
                end = pp.creep_end(target, x, k, push_force, push_max, push_down)
                largest = max(largest, float(np.linalg.norm(end - target)))
                dur = max(0.3, float(np.linalg.norm(end - anchor)) / speed)
                seg, watch = (anchor.copy(), end, t, dur), pp.CreepWatch(target, tol)
        a_vel = np.zeros(3)
        if seg is not None:
            a0, a1, t0, dur = seg
            s = min(1.0, (t - t0) / dur)
            anchor = a0 + (a1 - a0) * s
            a_vel = (a1 - a0) / dur if s < 1.0 else np.zeros(3)
            if t >= next_watch:
                next_watch = t + 0.02
                res = watch.update(x, t)
                if res == "away":
                    outcome = "away"
                if res:
                    anchor, seg = x.copy(), None          # cancel -> hold where it is
                    pause_until = t + 0.3                 # then re-check and re-aim
            if seg is not None and s >= 1.0:
                seg = None                                # ran out: re-aim
        step_physics(a_vel)
        lowest = min(lowest, x[2])
        t += dt
    return outcome, x, lowest, largest


@pytest.mark.parametrize("short", [
    [0.0335, 0.0006, 0.0158],      # 2026-12-01 run 2: 3.7 cm short (outward + above)
    [0.0272, 0.0064, 0.034],       # run 3: 4.4 cm short
])
def test_reaches_the_spot_from_where_friction_left_it(short):
    outcome, end, lowest, largest = simulate(SPOT + short, bias=(-0.7, 0.0, -0.7))
    assert outcome == "arrived"
    assert np.linalg.norm(end - SPOT) <= 0.015 + 0.003          # stops close after the cancel
    assert lowest >= SPOT[2] - 0.015
    assert largest <= 0.06


def test_already_there_needs_no_push():
    outcome, end, _, largest = simulate(SPOT + [0.005, 0, 0])
    assert outcome == "arrived" and largest == 0.0


def test_straight_above_never_goes_below_the_down_limit():
    # 4 cm above with 5 N breakaway: the 1.5 cm floor caps the pull at 3.3 N,
    # so it can't break free and gives up -- without going near the table.
    outcome, end, lowest, _ = simulate(SPOT + [0, 0, 0.04], f_static=5.0)
    assert outcome == "timeout"
    assert lowest >= SPOT[2] - 0.015
    # With the vertical breakaway the arm showed (~3 N), it gets there.
    outcome, end, lowest, _ = simulate(SPOT + [0, 0, 0.04], f_static=3.0)
    assert outcome == "arrived" and lowest >= SPOT[2] - 0.015


def test_creep_end_limits():
    grip = SPOT + [0.03, 0.0, 0.0]
    end = pp.creep_end(SPOT, grip, 60.0, 6.0, 0.06, 0.015)
    assert np.linalg.norm(end - grip) * 60 <= 6.0 + 1e-9         # pull limit
    assert np.allclose((end - SPOT)[1:], 0) and end[0] < SPOT[0]  # past the spot, along the error
    end = pp.creep_end(SPOT, SPOT + [0, 0, 0.05], 60.0, 6.0, 0.06, 0.015)
    assert end[2] == pytest.approx(SPOT[2] - 0.015)              # floor near the table
    far = pp.creep_end(SPOT, SPOT + [0.2, 0, 0], 60.0, 6.0, 0.06, 0.015)
    assert np.allclose(far, SPOT)                                # already pulling > 6 N


def test_watch():
    w = pp.CreepWatch(SPOT, 0.015, away_m=0.01)
    assert w.update(SPOT + [0.04, 0, 0], 0.0) is None
    assert w.update(SPOT + [0.039, 0, 0], 1.0) is None            # creeping in slowly
    assert w.update(SPOT + [0.051, 0, 0], 2.0) == "away"
    assert pp.CreepWatch(SPOT, 0.015).update(SPOT + [0.01, 0, 0], 0.0) == "arrived"
    fast = pp.CreepWatch(SPOT, 0.015, lead_s=0.15)
    fast.update(SPOT + [0.04, 0, 0], 0.0)
    assert fast.update(SPOT + [0.03, 0, 0], 0.02) == "arrived"  # 0.5 m/s: brake early
