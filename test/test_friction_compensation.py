"""FrictionCompensator: plain Python, no ROS."""

import numpy as np
import pytest

from springcontroller.friction_compensation import FrictionCompensator

FC = [0.35, 0.53, 0.2, 0.52, 0.3, 0.59, 0.0]


def comp(**kw):
    return FrictionCompensator(coulomb_nm=FC, enabled=True, **kw)


def test_off_by_default_and_when_disabled():
    assert not np.any(FrictionCompensator(coulomb_nm=FC).compute(np.ones(7), np.ones(7)))
    assert not np.any(comp(scale=0.0).compute(np.ones(7), np.ones(7)))


def test_moving_follows_velocity_at_scale():
    c = comp(scale=0.6)
    tau = c.compute(np.full(7, 0.5), np.zeros(7))         # well past the band
    assert np.allclose(tau, 0.6 * np.array(FC), atol=1e-6)
    assert np.allclose(c.compute(np.full(7, -0.5), np.zeros(7)), -tau)


def test_never_exceeds_scale_times_friction():
    c = comp(scale=0.6, static_assist=1.0)
    rng = np.random.default_rng(0)
    for _ in range(200):
        tau = c.compute(rng.normal(0, 0.05, 7), rng.normal(0, 2, 7))
        assert np.all(np.abs(tau) <= 0.6 * np.array(FC) + 1e-9)


def test_at_rest_assists_only_where_springs_push():
    c = comp(scale=0.6, static_assist=0.5, assist_band_nm=0.5)
    tau = c.compute(np.zeros(7), [1.0, -1.0, 0.0, 0.25, 0, 0, 0])
    assert tau[0] == pytest.approx(0.6 * 0.5 * 0.35)
    assert tau[1] == pytest.approx(-0.6 * 0.5 * 0.53)
    assert tau[2] == 0.0                                   # no spring torque: nothing
    assert tau[3] == pytest.approx(0.6 * 0.5 * 0.52 * 0.5)  # half the band
    assert not np.any(c.compute(np.zeros(7), np.zeros(7)))


def test_velocity_noise_at_rest_stays_small():
    # 0.01 deg/s of noise (what the Gen2 reports at rest) vs a 0.02 rad/s band
    c = comp(scale=0.6)
    tau = c.compute(np.radians(np.full(7, 0.01)), np.zeros(7))
    assert np.all(np.abs(tau) < 0.01 * np.array(FC) + 1e-12)


def test_joint_without_friction_value_gets_nothing():
    c = FrictionCompensator(coulomb_nm=[0.5, 0.5], enabled=True)
    tau = c.compute(np.ones(7), np.ones(7))
    assert tau[0] > 0 and not np.any(tau[2:])


@pytest.mark.parametrize("name,value,ok", [
    ("enabled", True, True), ("enabled", 1, False),
    ("scale", 0.8, True), ("scale", 1.2, False), ("scale", -0.1, False),
    ("velocity_band_rad_s", 0.0, False), ("assist_band_nm", 0.3, True),
    ("static_assist", 1.5, False), ("coulomb_nm", FC, True),
    ("coulomb_nm", FC[:3], False), ("coulomb_nm", [-1] + FC[1:], False),
    ("scale", "x", False),
])
def test_validate(name, value, ok):
    assert (FrictionCompensator.validate(name, value, 7) is None) == ok


def test_updated_is_a_copy():
    c = comp()
    d = c.updated({"scale": 0.3, "coulomb_nm": [0.1] * 7, "enabled": False})
    assert c.scale == 0.6 and c.enabled and c.coulomb_nm == FC
    assert d.scale == 0.3 and not d.enabled and d.coulomb_nm == [0.1] * 7


def test_validate_accepts_rclpy_double_arrays():
    import array
    assert FrictionCompensator.validate("coulomb_nm", array.array("d", FC), 7) is None
    assert FrictionCompensator.validate("coulomb_nm", "0.3", 7) is not None
