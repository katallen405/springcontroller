"""virtual_spring_node's live friction_compensation.* callback, on a stand-in
node -- no rclpy init, no node."""

import types
import unittest.mock

from springcontroller.friction_compensation import FrictionCompensator
from springcontroller.virtual_spring_node import VirtualSpringNode

FC = [0.35, 0.53, 0.2, 0.52, 0.3, 0.59, 0.0]


def node():
    n = types.SimpleNamespace(
        _arm=types.SimpleNamespace(n_dof=7),
        _friction=FrictionCompensator(coulomb_nm=FC),
        get_logger=lambda: unittest.mock.Mock())
    return n


def param(name, value):
    return types.SimpleNamespace(name=name, value=value)


def call(n, *params):
    return VirtualSpringNode._on_friction_parameters(n, list(params))


def test_enable_and_scale_live():
    n = node()
    old = n._friction
    res = call(n, param("friction_compensation.enabled", True),
               param("friction_compensation.scale", 0.4))
    assert res.successful
    assert n._friction is not old                       # swapped in whole
    assert n._friction.enabled and n._friction.scale == 0.4 and n._friction.coulomb_nm == FC


def test_bad_values_refused_and_nothing_changes():
    n = node()
    old = n._friction
    for p in (param("friction_compensation.scale", 1.5),
              param("friction_compensation.coulomb_nm", [0.3] * 3),
              param("friction_compensation.velocity_band_rad_s", 0.0),
              param("friction_compensation.bogus", 1.0)):
        res = call(n, p)
        assert not res.successful and "friction_compensation." in res.reason
    assert n._friction is old


def test_other_parameters_ignored():
    n = node()
    old = n._friction
    assert call(n, param("trajectory_spring.stiffness", 80.0)).successful
    assert n._friction is old
