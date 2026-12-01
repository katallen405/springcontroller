"""Pure parts of tools/stability_step_test.py (plain Python; nothing here
starts rclpy or reaches the robot)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

PATH = (Path(__file__).resolve().parents[1] / "springcontroller" / "tools"
        / "stability_step_test.py")
spec = importlib.util.spec_from_file_location("stability_step_test", PATH)
st = importlib.util.module_from_spec(spec)
sys.modules["stability_step_test"] = st
spec.loader.exec_module(st)


def test_no_ros_imported_at_module_level():
    assert "rclpy" not in vars(st)


def test_parse_ladder():
    assert st.parse_ladder("60:5,100:10") == [(60.0, 5.0), (100.0, 10.0)]
    for bad in ("0:5", "60:-1", "60"):
        with pytest.raises(ValueError):
            st.parse_ladder(bad)


def test_steps_sized_by_force_above_breakaway():
    assert st.step_size(60, 8.0) == pytest.approx(0.1333, abs=1e-3)
    assert st.step_size(150, 8.0) == pytest.approx(0.0533, abs=1e-3)
    assert st.step_size(30, 8.0) == 0.15                       # capped
    assert st.step_size(60, 8.0, fixed=0.02) == 0.02
    for k in (60, 80, 100, 150):                               # >= 5 N breakaway
        assert k * st.step_size(k, 8.0) >= 5.0


def test_step_targets_out_and_back():
    moves = st.step_targets([0.1, 0.2, 0.4], 0.05, "xz")
    assert [m["label"] for m in moves] == ["+x", "+x back", "+z", "+z back"]
    assert np.allclose(moves[0]["target"], [0.15, 0.2, 0.4])
    assert np.allclose(moves[1]["target"], [0.1, 0.2, 0.4])
    assert np.allclose(moves[2]["target"], [0.1, 0.2, 0.45])


def test_move_timed_from_where_the_gripper_is():
    # 2026-12-01: gripper 2.6 mm off the start made a 0.3 s "1.5 cm" move 1.77 cm
    # -> 0.11 m/s, refused. Timing from the real distance keeps it under the limit.
    frm, target = [-0.6189, -0.2388, 0.4248], [-0.6199, -0.2211, 0.4248]
    dur = st.move_duration(frm, target, 0.10)
    assert st.peak_speed(frm, target, dur) <= 0.10 * st.SPEED_MARGIN + 1e-9
    assert st.move_duration(frm, frm, 0.10) == 0.3              # minimum
    big = st.move_duration([0, 0, 0], [0.133, 0, 0], 0.10)
    assert 3.0 < big < 3.2


def response(kind, t, step=0.05, t_end=1.2):
    """Gripper samples along x for a step from 0 to `step`."""
    x = np.where(t < t_end, step * t / t_end, step)
    s = np.clip(t - t_end, 0, None)
    if kind == "damped":
        x = x + np.where(t >= t_end, -0.004 * np.exp(-s / 0.1), 0)
    elif kind == "overshoot":
        x = x + np.where(t >= t_end, 0.02 * np.exp(-s / 0.4) * np.sin(2 * np.pi * 2 * s), 0)
    elif kind == "ringing":
        x = x + np.where(t >= t_end, 0.003 * np.sin(2 * np.pi * 3.5 * s), 0)
    elif kind == "stuck":                        # 2026-12-01: friction, ~1 mm of 15
        x = np.minimum(x, 0.001)
    elif kind == "short":                        # breaks free, stops 2 cm short
        x = np.minimum(x, step - 0.02)
    return np.stack([x, np.zeros_like(t), np.zeros_like(t)], axis=1)


T = np.arange(0, 4.2, 0.01)
A, B = [0, 0, 0], [0.05, 0, 0]


def test_damped_step_settles_quickly_without_overshoot():
    a = st.analyse_step(T, response("damped", T), A, B, 1.2)
    assert a["overshoot_pct"] == 0.0 and a["travel_pct"] > 99
    assert a["settle_s"] is not None and a["settle_s"] < 0.2
    assert a["ring_mm"] < 0.5 and abs(a["short_mm"]) < 0.5


def test_overshoot_is_measured():
    a = st.analyse_step(T, response("overshoot", T), A, B, 1.2)
    assert 20 < a["overshoot_pct"] < 40
    assert a["settle_s"] is not None and a["settle_s"] > 0.3


def test_sustained_ringing_never_settles_and_its_frequency_is_found():
    a = st.analyse_step(T, response("ringing", T), A, B, 1.2)
    assert a["settle_s"] is None
    assert 1.8 < a["ring_mm"] < 2.4              # 3 mm amplitude -> 2.1 mm RMS
    assert abs(a["ring_hz"] - 3.5) <= 1.0        # 1 s window: 1 Hz bins


def test_stuck_arm_reads_as_static_error_not_ringing():
    a = st.analyse_step(T, response("stuck", T, step=0.015), A, [0.015, 0, 0], 0.3)
    assert a["travel_pct"] < 10 and a["short_mm"] > 13
    assert a["ring_mm"] < 0.1 and a["ring_hz"] == 0.0
    assert a["settle_s"] is not None             # it's at rest, just short


def test_stopping_short_is_static_error():
    a = st.analyse_step(T, response("short", T), A, B, 1.2)
    assert a["travel_pct"] == pytest.approx(60, abs=1)
    assert a["short_mm"] == pytest.approx(20, abs=0.5)
    assert a["overshoot_pct"] == 0.0


def test_step_back_is_measured_along_its_own_direction():
    back = np.array(B) - response("overshoot", T)
    a = st.analyse_step(T, back, B, A, 1.2)
    assert 20 < a["overshoot_pct"] < 40


def test_cli_rejects_bad_arguments():
    for argv in (["--step", "0.3"], ["--axes", "xw"], ["--force", "12"],
                 ["--max-step", "0.5"]):
        with pytest.raises(SystemExit):
            st.main(argv)


def test_resting_past_the_target_is_negative():
    # 2026-12-01 down moves: gravity carried the arm ~6 mm past the start
    pos = np.stack([np.minimum(T / 1.2, 1.0) * 0.077 + np.where(T > 1.2, 0.0066, 0),
                    0 * T, 0 * T], axis=1)
    a = st.analyse_step(T, pos, A, [0.077, 0, 0], 1.2)
    assert a["short_mm"] == pytest.approx(-6.6, abs=0.1)
    assert a["overshoot_pct"] == pytest.approx(8.6, abs=0.2)
