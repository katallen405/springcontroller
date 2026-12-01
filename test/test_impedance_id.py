"""
test_impedance_id.py

Tests for analysis/impedance_id: every fit is checked against a simulated
1-DOF arm with known mass, damping, friction and bias. The end-to-end
test writes a small synthetic UR3e bag to a temp folder (file I/O only:
no ROS nodes, nothing joins the ROS graph) and runs fit + summary on it.
"""

import csv
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis", "impedance_id"))
import idbag  # noqa: E402
import idfit  # noqa: E402
import impedance_id  # noqa: E402

DT = 0.01  # 100 Hz joint states
RNG = np.random.default_rng(0)


def simulate(M, b, K=0.0, Fc=0.0, Fb=0.0, F=lambda t: 0.0, x0=0.0, hold_until=0.0,
             T=6.0, dt_sim=1e-4, noise=1e-4):
    """
    M x'' + b x' + Fc sign(x') + K x = F(t) + Fb, with stick-slip friction
    (static = Coulomb). Before hold_until the arm is held still at x0.
    Returns 100 Hz samples (t, x_noisy, x_true, F_samples).
    """
    n = int(round(T / dt_sim))
    every = int(round(DT / dt_sim))
    x, v = x0, 0.0
    ts, xs, fs = [], [], []
    for i in range(n):
        t = i * dt_sim
        if i % every == 0:
            ts.append(t)
            xs.append(x)
            fs.append(F(t))
        if t < hold_until:
            continue
        Fa = F(t) + Fb - K * x - b * v
        if abs(v) < 1e-6:
            if abs(Fa) <= Fc:
                v = 0.0
                continue
            acc = (Fa - Fc * np.sign(Fa)) / M
        else:
            acc = (Fa - Fc * np.sign(v)) / M
        v_new = v + acc * dt_sim
        if v != 0 and np.sign(v_new) != np.sign(v) and Fc > 0:
            v_new = 0.0       # friction can stop it, not reverse it
        v = v_new
        x += v * dt_sim
    t = np.array(ts)
    x_true = np.array(xs)
    return t, x_true + RNG.normal(0, noise, len(t)), x_true, np.array(fs)


def derivs(x):
    return idfit.sg_derivs(x, DT)


# ── Oscillation (step 1 test 4) ───────────────────────────────────────────────

def test_oscillation_recovers_mass_and_damping():
    M, b, K = 2.0, 4.0, 100.0
    t, x, _, _ = simulate(M, b, K, x0=0.03, hold_until=0.5)
    r = idfit.fit_oscillation(t, x)
    assert r["model"] == "underdamped"
    assert r["r2"] > 0.99
    md = idfit.oscillation_to_mass_damping(r["wn"], r["zeta"], K)
    assert md["M"] == pytest.approx(M, rel=0.03)
    assert md["b_robot"] == pytest.approx(b, rel=0.10)
    assert r["release_s"] == pytest.approx(0.5, abs=0.03)


def test_oscillation_subtracts_commanded_damping():
    M, b, K, D = 2.0, 4.0, 100.0, 3.0
    t, x, _, _ = simulate(M, b + D, K, x0=0.03, hold_until=0.5)
    r = idfit.fit_oscillation(t, x)
    md = idfit.oscillation_to_mass_damping(r["wn"], r["zeta"], K, D)
    assert md["b_total"] == pytest.approx(b + D, rel=0.08)
    assert md["b_robot"] == pytest.approx(b, rel=0.15)


def test_overdamped_oscillation_fit():
    M, b, K = 2.0, 60.0, 100.0
    t, x, _, _ = simulate(M, b, K, x0=0.03, hold_until=0.5, T=5.0)
    r = idfit.fit_oscillation(t, x)
    assert r["model"] == "overdamped"
    assert r["zeta"] > 1
    md = idfit.oscillation_to_mass_damping(r["wn"], r["zeta"], K)
    assert md["M"] == pytest.approx(M, rel=0.15)
    assert md["b_robot"] == pytest.approx(b, rel=0.15)


def test_decay_type_hint():
    viscous = 3.0 * 0.7 ** np.arange(6)
    coulomb = 3.0 - 0.4 * np.arange(6)
    assert idfit.decay_type(viscous) == "viscous"
    assert idfit.decay_type(coulomb) == "coulomb"
    assert idfit.decay_type([1.0, 0.5]) == "unclear"


def test_decay_type_from_simulated_coulomb_friction():
    t, x, _, _ = simulate(2.0, 0.0, 100.0, Fc=0.15, x0=0.03, hold_until=0.5, noise=2e-5)
    r = idfit.fit_oscillation(t, x)
    assert r["decay"] == "coulomb"


# ── Pull (test 3) and the force-speed line ────────────────────────────────────

def test_pulls_give_damping_and_coulomb_friction():
    M, b, Fc = 2.0, 8.0, 1.5
    forces, speeds = [], []
    for Fp in (3.0, 5.0, 8.0):
        t, x, _, _ = simulate(M, b, Fc=Fc, F=lambda tt, Fp=Fp: Fp if 0.5 <= tt < 4.0 else 0.0,
                              T=5.0)
        _, v, _ = derivs(x)
        r = idfit.fit_pull(t, v)
        assert r["v_steady"] == pytest.approx((Fp - Fc) / b, rel=0.03)
        forces.append(Fp)
        speeds.append(r["v_steady"])
    line = idfit.fit_force_speed_line(forces, speeds)
    assert line["b"] == pytest.approx(b, rel=0.05)
    assert line["Fc"] == pytest.approx(Fc, abs=0.2)
    assert line["r2"] > 0.99


def test_force_speed_line_needs_two_speeds():
    assert np.isnan(idfit.fit_force_speed_line([3.0], [0.1])["b"])


# ── Direct regression with a force sensor ─────────────────────────────────────

def test_regress_dynamics_recovers_all_parameters():
    # pushed back and forth, so Coulomb friction and bias are separable
    M, b, Fc, Fb = 2.0, 6.0, 1.0, 0.5
    F = lambda t: 6.0 * np.sin(2 * np.pi * 0.5 * t) if t > 0.3 else 0.0  # noqa: E731
    t, x, _, f = simulate(M, b, Fc=Fc, Fb=Fb, F=F, T=8.0)
    xs, v, a = derivs(x)
    r = idfit.regress_dynamics(f, v, a, x=xs)
    assert r["two_sided"]
    assert r["M"] == pytest.approx(M, rel=0.10)
    assert r["b"] == pytest.approx(b, rel=0.10)
    assert r["Fc"] == pytest.approx(Fc, abs=0.3)
    assert r["F_bias"] == pytest.approx(Fb, abs=0.3)


def test_regress_dynamics_one_way_merges_friction_and_bias():
    M, b, Fc, Fb = 2.0, 6.0, 1.0, 0.5
    F = lambda t: 4.0 + 3.0 * np.sin(2 * np.pi * 0.8 * t) if t > 0.3 else 0.0  # noqa: E731
    t, x, _, f = simulate(M, b, Fc=Fc, Fb=Fb, F=F, T=6.0)
    xs, v, a = derivs(x)
    r = idfit.regress_dynamics(f, v, a, x=xs)
    assert not r["two_sided"]
    assert np.isnan(r["Fc"]) and np.isnan(r["F_bias"])
    assert r["const"] == pytest.approx(Fc - Fb, abs=0.3)
    assert r["M"] == pytest.approx(M, rel=0.10)
    assert r["b"] == pytest.approx(b, rel=0.10)


def test_regress_dynamics_removes_test_spring():
    M, b, K = 2.0, 4.0, 100.0
    t, x, _, f = simulate(M, b, K, x0=0.03, hold_until=0.5)
    xs, v, a = derivs(x)
    # hands-off oscillation: measured external force is zero after release
    r = idfit.regress_dynamics(f, v, a, x=xs, k_test=K, mask=t > 0.6)
    assert r["M"] == pytest.approx(M, rel=0.10)
    assert r["b"] == pytest.approx(b, rel=0.25)


# ── Drift (test 1) and breakaway (test 2) ─────────────────────────────────────

def test_drift_initial_acceleration_and_terminal_speed():
    M, b, Fb = 2.0, 4.0, 1.0
    t, x, _, _ = simulate(M, b, Fb=Fb, hold_until=0.5, T=4.0)
    _, v, _ = derivs(x)
    r = idfit.fit_drift(t, x, v)
    assert r["moved"]
    assert r["a0"] == pytest.approx(Fb / M, rel=0.2)
    assert r["v_terminal"] == pytest.approx(Fb / b, rel=0.05)
    assert r["terminal_reached"]


def test_drift_with_friction_needs_fc_added_back():
    M, b, Fc, Fb = 2.0, 4.0, 0.3, 1.0
    t, x, _, _ = simulate(M, b, Fc=Fc, Fb=Fb, hold_until=0.5, T=4.0)
    _, v, _ = derivs(x)
    r = idfit.fit_drift(t, x, v)
    assert r["a0"] == pytest.approx((Fb - Fc) / M, rel=0.2)
    assert M * r["a0"] + Fc == pytest.approx(Fb, rel=0.1)
    assert b * r["v_terminal"] + Fc == pytest.approx(Fb, rel=0.05)


def test_drift_no_motion():
    t = np.arange(0, 3, DT)
    x = RNG.normal(0, 1e-5, len(t))
    _, v, _ = derivs(x)
    assert not idfit.fit_drift(t, x, v)["moved"]


def test_breakaway_force_from_sensor():
    Fs = 1.5
    t, x, _, f = simulate(2.0, 5.0, Fc=Fs, F=lambda tt: tt, T=3.0)  # 1 N/s ramp
    _, v, _ = derivs(x)
    r = idfit.fit_breakaway(t, v, f)
    assert r["moved"]
    assert r["Fs_measured"] == pytest.approx(Fs, rel=0.15)


def test_breakaway_force_from_lagging_balance():
    """The camera balance (30 Hz, 5-frame median) shows the peak late; the
    balance window around the onset still finds Fs."""
    Fs = 1.5
    t, x, _, f = simulate(2.0, 5.0, Fc=Fs, F=lambda tt: min(tt, 1.6), T=3.0)
    _, v, _ = derivs(x)
    tb, fb = _balance_samples(t, f)
    f_bal = np.interp(t, tb, fb)
    r = idfit.fit_breakaway(t, v, f_bal, **impedance_id.BALANCE_WINDOW)
    assert r["Fs_measured"] == pytest.approx(Fs, rel=0.10)


# ── Stability (step 2) ────────────────────────────────────────────────────────

def test_stability_settles():
    t, x, _, _ = simulate(2.0, 8.0, 200.0, x0=0.02, hold_until=0.5, T=4.0)
    _, v, _ = derivs(x)
    r = idfit.stability_metrics(t, x, v)
    assert r["stable"]
    assert r["decay_ratio"] < 0.2


def test_stability_growing_oscillation_is_unstable():
    t, x, _, _ = simulate(2.0, -1.0, 200.0, x0=0.02, hold_until=0.5, T=4.0)
    _, v, _ = derivs(x)
    r = idfit.stability_metrics(t, x, v)
    assert not r["stable"]
    assert r["decay_ratio"] > 1


def test_stability_detects_chatter_in_torques():
    t, x, _, _ = simulate(2.0, 8.0, 200.0, x0=0.02, hold_until=0.5, T=4.0)
    _, v, _ = derivs(x)
    tau = np.column_stack([0.05 * np.sin(2 * np.pi * 30 * t), np.zeros_like(t)])
    r = idfit.stability_metrics(t, x, v, tau=tau)
    assert r["tau_hf_fraction"] > 0.9
    assert not r["stable"]


def test_passivity_k_max():
    assert idfit.passivity_k_max(5.0, 0.0, 0.01) == pytest.approx(1000.0)
    assert idfit.passivity_k_max(5.0, 2.0, 0.01) == pytest.approx(600.0)
    assert np.isnan(idfit.passivity_k_max(2.0, 3.0, 0.01))


# ── Axes ──────────────────────────────────────────────────────────────────────

def test_motion_axis_auto_and_labels():
    s = np.linspace(0, 0.05, 50)
    u_true = np.array([0.0, -1.0, 0.0])
    P = np.outer(s, u_true) + RNG.normal(0, 1e-4, (50, 3))
    u = idfit.motion_axis(P, "auto")
    assert abs(u @ u_true) == pytest.approx(1.0, abs=1e-3)
    assert idfit.axis_label(u) == "y"          # signed so largest component is +
    assert idfit.axis_label(-u) == "-y"
    assert idfit.off_axis_fraction(P, u) < 0.05
    np.testing.assert_allclose(idfit.motion_axis(P, "1,1,0"), np.array([1, 1, 0]) / np.sqrt(2))
    with pytest.raises(ValueError):
        idfit.motion_axis(P, "w")


# ── Kinematics ────────────────────────────────────────────────────────────────

def test_ur3e_dh_zero_pose():
    # All joints at 0: arm straight out along -x. Known UR closed form:
    # (a2 + a3, -(d4 + d6), d1 - d5)
    P, Rm = idbag.make_fk("ur3e")(np.zeros((1, 6)))
    np.testing.assert_allclose(P[0], [-0.24355 - 0.2132, -(0.13105 + 0.0921), 0.15185 - 0.08535],
                               atol=1e-9)
    np.testing.assert_allclose(Rm[0] @ Rm[0].T, np.eye(3), atol=1e-12)


@pytest.mark.parametrize("robot", ["gen2", "gen3"])
def test_kinova_fk_loads(robot):
    pytest.importorskip("pinocchio")
    fk = idbag.make_fk(robot)
    q = np.zeros((2, 7))
    q[1, 0] = 0.5                                # turn the base joint
    P, Rm = fk(q)
    assert np.all(np.isfinite(P))
    np.testing.assert_allclose(Rm[0] @ Rm[0].T, np.eye(3), atol=1e-9)
    # turning joint 1 (about base z) keeps the tip's height and radius
    # (to 1e-6: the URDF's joint axes are rounded)
    assert P[1, 2] == pytest.approx(P[0, 2], abs=1e-6)
    assert np.hypot(*P[1, :2]) == pytest.approx(np.hypot(*P[0, :2]), abs=1e-6)


def test_wrench_to_base():
    Rz = np.array([[[0, -1, 0], [1, 0, 0], [0, 0, 1]]], dtype=float)
    np.testing.assert_allclose(idbag.wrench_to_base([[1, 0, 0]], Rz, "tool"), [[0, 1, 0]])
    np.testing.assert_allclose(idbag.wrench_to_base([[1, 0, 0]], Rz, "base"), [[1, 0, 0]])


# ── CLI helpers ───────────────────────────────────────────────────────────────

def test_motion_windows_merge_and_drop():
    t = np.arange(0, 10, 0.1)
    s = np.zeros_like(t)
    s[(t > 1) & (t < 2)] = 1        # burst
    s[(t > 2.5) & (t < 3)] = 1      # merges with the first (gap 0.5 s)
    s[(t > 6) & (t < 6.15)] = 1     # blip, dropped
    w = impedance_id.motion_windows(t, s, 0.5)
    assert len(w) == 1
    assert w[0][0] == pytest.approx(1.1) and w[0][1] == pytest.approx(2.9)


def _row(**kw):
    base = {"robot": "gen2", "pose": "P1", "axis_label": "x", "dt": "0.01", "error": ""}
    base.update({k: str(v) for k, v in kw.items()})
    return base


def test_summary_tables():
    rows = [
        _row(test="oscillation", M="2.0", b_robot="5.0"),
        _row(test="oscillation", M="2.2", b_robot="5.4"),
        _row(test="drift", a0="0.5", v_terminal="0.1", terminal_reached="True"),
        _row(test="pull", force_n="3", v_steady="0.1875"),
        _row(test="pull", force_n="5", v_steady="0.4375"),
        _row(test="breakaway", force_n="1.6"),
        _row(test="breakaway", force_n="1.4"),
        _row(test="stability", k_test="100", d_test="0", stable="True"),
        _row(test="stability", k_test="200", d_test="0", stable="True"),
        _row(test="stability", k_test="400", d_test="0", stable="False"),
        _row(test="stability", k_test="800", d_test="0", stable="False"),
        _row(test="oscillation", error="boom"),
    ]
    step1, step2 = impedance_id.summarize(rows)
    assert len(step1) == 1
    s = step1[0]
    assert s["M_kg"] == pytest.approx(2.1)
    assert s["b_Ns_per_m"] == pytest.approx(5.2)
    # M*a0 plus the sliding friction the drift had to overcome
    assert s["F_bias_N"] == pytest.approx(2.1 * 0.5 + 1.5)
    assert s["F_bias_check_b_v"] == pytest.approx(5.2 * 0.1 + 1.5)
    assert s["Fs_N"] == pytest.approx(1.5)
    assert s["b_pull"] == pytest.approx(8.0)
    assert s["Fc_pull"] == pytest.approx(1.5)
    assert len(step2) == 1
    k = step2[0]
    assert k["K_stable_max"] == 200 and k["K_first_unstable"] == 400
    assert k["K_working_max"] == 100
    assert k["K_passivity_pred"] == pytest.approx(2 * 5.2 / 0.01)
    assert k["points"] == "100 200 400* 800*"


# ── End to end: synthetic UR3e bag -> fit -> summary ──────────────────────────

def _balance_samples(t, f, hz=30.0, window=5):
    """What spring_balance_reader publishes for a force f(t): cord tension
    (>= 0) sampled at `hz`, median of the last `window` frames."""
    tb = np.arange(t[0], t[-1], 1.0 / hz)
    raw = np.clip(np.interp(tb, t, f), 0.0, None)
    med = np.array([np.median(raw[max(0, i - window + 1):i + 1]) for i in range(len(raw))])
    return tb, med


def _write_ur3e_bag(path, segments, spring_states=(), wrench=True, balance=False, labels=()):
    """
    segments: list of (t_offset, t, x_tangent, f_tangent or None). The tip
    moves along the shoulder-pan tangent: joint 1 = x / r, where r is the
    tip's distance from the base z axis; the wrench is that tangential
    force, expressed in the tool frame.
    spring_states: (time, snapshot dict) pairs written as the
    virtual_spring_node's JSON ~/spring_states.
    wrench: write the wrist sensor (False: a robot without one, like the Gen2/Gen3).
    balance: also write the camera spring balance (see _balance_samples).
    labels: (time, text) pairs written as /impedance_id/label.
    """
    rosbag2_py = pytest.importorskip("rosbag2_py")
    from rclpy.serialization import serialize_message
    from geometry_msgs.msg import WrenchStamped
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String

    w = rosbag2_py.SequentialWriter()
    w.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
           rosbag2_py.ConverterOptions("", ""))
    topics = [("/joint_states", "sensor_msgs/msg/JointState"),
              (idbag.SPRING_STATES_TOPIC, "std_msgs/msg/String")]
    if wrench:
        topics.append((idbag.ROBOTS["ur3e"]["wrench"], "geometry_msgs/msg/WrenchStamped"))
    if balance:
        topics.append((idbag.BALANCE_TOPIC, "geometry_msgs/msg/WrenchStamped"))
    if labels:
        topics.append((idbag.LABEL_TOPIC, "std_msgs/msg/String"))
    for i, (name, typ) in enumerate(topics):
        try:
            meta = rosbag2_py.TopicMetadata(id=i, name=name, type=typ,
                                            serialization_format="cdr")
        except TypeError:
            meta = rosbag2_py.TopicMetadata(name=name, type=typ, serialization_format="cdr")
        w.create_topic(meta)

    q_home = np.array([0.3, -1.2, 1.4, -1.8, -1.57, 0.2])
    P0, _ = idbag.make_fk("ur3e")(q_home[None])
    r = np.hypot(P0[0, 0], P0[0, 1])
    t_base = 1_700_000_000.0
    for ts, text in labels:
        w.write(idbag.LABEL_TOPIC, serialize_message(String(data=text)),
                int((t_base + ts) * 1e9))
    for ts, snap in spring_states:
        w.write(idbag.SPRING_STATES_TOPIC, serialize_message(String(data=json.dumps(snap))),
                int((t_base + ts) * 1e9))
    for t_off, t, x, f in segments:
        if balance and f is not None:
            for tb, fb in zip(*_balance_samples(t, f)):
                stamp = t_base + t_off + tb
                ws = WrenchStamped()
                ws.header.stamp.sec, ws.header.stamp.nanosec = int(stamp), int((stamp % 1) * 1e9)
                ws.header.frame_id = "spring_balance"
                ws.wrench.force.z = float(fb)
                w.write(idbag.BALANCE_TOPIC, serialize_message(ws), int(stamp * 1e9) + 2000)
        for ti, xi, fi in zip(t, x, f if f is not None else [None] * len(t)):
            q = q_home.copy()
            q[0] += xi / r
            stamp = t_base + t_off + ti
            js = JointState()
            js.header.stamp.sec, js.header.stamp.nanosec = int(stamp), int((stamp % 1) * 1e9)
            js.name = list(idbag.UR3E_JOINTS)
            js.position = q.tolist()
            ns = int(stamp * 1e9)
            w.write("/joint_states", serialize_message(js), ns)
            if not wrench:
                continue
            # wrench: tangential force (direction of increasing joint 1) in tool frame
            P, Rm = idbag.make_fk("ur3e")(q[None])
            tang = np.array([-P[0, 1], P[0, 0], 0.0])
            tang /= np.linalg.norm(tang)
            f_base = (fi or 0.0) * tang
            f_tool = Rm[0].T @ f_base
            ws = WrenchStamped()
            ws.header = js.header
            ws.header.frame_id = "tool0"
            ws.wrench.force.x, ws.wrench.force.y, ws.wrench.force.z = f_tool.tolist()
            w.write(idbag.ROBOTS["ur3e"]["wrench"], serialize_message(ws), ns + 1000)
    del w


# ── Poses and spring states ─────────────────────────────────────────────────

def _prow(robot="gen3", pose="", q=None, test="pull"):
    return {"robot": robot, "pose": pose, "test": test,
            "_q0": None if q is None else np.asarray(q, dtype=float)}


def test_assign_poses_groups_by_joint_angles():
    a = [0.0, 0.5, 1.0, -1.0, 0.0, 0.3, 0.0]
    near = [x + 0.05 for x in a]                       # same pose, drifted a bit
    far = list(a)
    far[1] += 0.6                                      # shoulder moved: new pose
    wrapped = list(a)
    wrapped[0] = 2 * np.pi - 0.05                      # continuous joint, = -0.05
    rows = [_prow(q=a), _prow(q=near), _prow(q=far), _prow(q=wrapped),
            _prow(robot="gen2", q=a)]
    impedance_id.assign_poses(rows, 0.15)
    assert [r["pose"] for r in rows] == ["P1", "P1", "P2", "P1", "P1"]
    assert all(r["pose_source"] == "auto" for r in rows)


def test_assign_poses_keeps_typed_names_and_never_reuses_them():
    a = [0.0] * 7
    b = [0.5] * 7
    rows = [_prow(pose="P1", q=b), _prow(q=a), _prow(pose="home", q=a)]
    impedance_id.assign_poses(rows, 0.15)
    assert rows[0]["pose"] == "P1" and rows[0]["pose_source"] == "csv"
    assert rows[1]["pose"] == "P2"                     # P1 is taken by the typed label
    assert rows[2]["pose"] == "home"


def _snap(*springs, on=True, scale=1.0):
    return {"springs_on": on, "spring_scale": scale, "springs": list(springs)}


def _spring(name, typ="VirtualSpring", k=100.0, d=0.0, enabled=True):
    return {"name": name, "type": typ, "stiffness": k, "damping": d, "enabled": enabled}


def test_test_spring_from_states():
    one = idbag.test_spring_from_states(_snap(_spring("tip", k=80, d=2),
                                              _spring("off", enabled=False)))
    assert (one["k"], one["d"], one["active"], one["note"]) == (80, 2, ["tip"], "")
    # mid-ramp: what's acting is the scaled value
    assert idbag.test_spring_from_states(_snap(_spring("tip", k=80), scale=0.5))["k"] == 40
    two = idbag.test_spring_from_states(_snap(_spring("a"), _spring("b")))
    assert np.isnan(two["k"]) and "several position springs" in two["note"]
    extra = idbag.test_spring_from_states(_snap(_spring("tip"), _spring("j7", "JointSpring")))
    assert extra["k"] == 100 and "j7" in extra["note"]
    assert idbag.test_spring_from_states(_snap(_spring("tip"), on=False))["active"] == []
    assert "no spring_states" in idbag.test_spring_from_states(None)["note"]


def test_springs_at_picks_latest_snapshot():
    data = {"springs_t": np.array([0.0, 1.0, 2.0]), "springs": ["a", "b", "c"]}
    assert idbag.springs_at(data, 1.5) == "b"
    assert idbag.springs_at(data, -1.0) == "a"
    assert idbag.springs_at({}, 1.0) is None


def test_apply_spring_states_fills_k_and_flags_springs_left_on():
    data = {"springs_t": np.array([0.0]), "springs": [_snap(_spring("tip", k=120, d=3))]}
    osc = {"test": "oscillation", "start": "0", "end": "4", "k_test": "", "d_test": ""}
    impedance_id.apply_spring_states(osc, data)
    assert (osc["k_test"], osc["d_test"], osc["k_source"]) == (120, 3, "bag")
    typed = {"test": "oscillation", "start": "0", "end": "4", "k_test": "50", "d_test": ""}
    impedance_id.apply_spring_states(typed, data)
    assert typed["k_test"] == "50" and typed["k_source"] == "csv"
    drift = {"test": "drift", "start": "0", "end": "4", "k_test": "", "d_test": ""}
    impedance_id.apply_spring_states(drift, data)
    assert "springs on" in drift["spring_note"]


def _ramp(t, on, off, rise=0.15):
    """0 -> 1 -> 0 with raised-cosine edges of `rise` seconds."""
    up = np.clip((t - on) / rise, 0, 1)
    down = np.clip((off - t) / rise, 0, 1)
    s = min(up, down)
    return 0.5 - 0.5 * np.cos(np.pi * s)


def test_axis_groups_cluster_nearby_directions():
    rows = [{"robot": "ur3e", "pose": "P1", "axis_label": "-0.62,0.79,0.00",
             "axis_vec": "-0.62,0.79,0.00"},
            {"robot": "ur3e", "pose": "P1", "axis_label": "0.69,-0.72,0.00",
             "axis_vec": "0.69,-0.72,0.00"},          # same line, other sign
            {"robot": "ur3e", "pose": "P1", "axis_label": "0.00,0.60,0.80",
             "axis_vec": "0.00,0.60,0.80"},           # different direction
            {"robot": "ur3e", "pose": "P1", "axis_label": "-x", "axis_vec": "-1,0,0"}]
    impedance_id.assign_axis_groups(rows)
    assert [r["_axis"] for r in rows] == ["dir1", "dir1", "dir2", "x"]


def test_end_to_end_ur3e_bag(tmp_path):
    pytest.importorskip("rosbag2_py")
    # Pulls kept to < 10 cm, like the real tests: the tip moves on an arc
    # around the base here, so long pulls would swing off the fitted axis.
    M, b, K = 1.5, 20.0, 400.0
    forces = (2.0, 3.0, 4.5)
    t1, x1, _, _ = simulate(M, b, K, x0=0.03, hold_until=0.5, T=5.0, noise=5e-5)
    pulls = []
    for Fp in forces:
        # a hand ramps a pull on and off over ~0.15 s, not as a step
        tp, xp, _, fp = simulate(M, b, Fc=1.0, F=lambda tt, Fp=Fp: Fp * _ramp(tt, 0.5, 1.1),
                                 T=4.0, noise=5e-5)
        pulls.append((tp, xp, fp))
    segs = [(0.0, t1, x1, np.zeros_like(t1))]
    off = 6.0
    for tp, xp, fp in pulls:
        # put back at the test pose before each test, as the procedure says
        segs.append((off, tp, xp, fp))
        off += 5.0
    # the test spring is on for the oscillation, everything off for the pulls
    spring_on = {"springs_on": True, "spring_scale": 1.0, "springs": [
        {"name": "test_tip", "type": "VirtualSpring", "enabled": True,
         "stiffness": K, "damping": 0.0}]}
    spring_off = {"springs_on": False, "spring_scale": 0.0, "springs": spring_on["springs"]}
    states = [(tt, spring_on) for tt in np.arange(0.0, 5.0, 0.1)]
    states += [(tt, spring_off) for tt in np.arange(5.0, 21.0, 0.1)]
    bag = tmp_path / "ur3e_test_bag"
    _write_ur3e_bag(bag, segs, states, balance=True)

    seg_csv = tmp_path / "segments.csv"
    with open(seg_csv, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(impedance_id.SEGMENT_COLUMNS)
        # pose, axis, k_test, d_test all blank: read from the bag
        wr.writerow([bag.name, "ur3e", "", "oscillation", 0.0, 5.0, "", "", "", "", ""])
        for i in range(3):
            s0 = 6.0 + 5.0 * i
            wr.writerow([bag.name, "ur3e", "", "pull", s0, s0 + 3.9, "", "", "", "", ""])

    out = tmp_path / "res"
    impedance_id.main(["fit", str(seg_csv), "--out", str(out)])
    with open(out / "results.csv", newline="") as fh:
        res = list(csv.DictReader(fh))
    assert all(not r.get("error") for r in res), [r.get("error") for r in res]
    osc = res[0]
    # filled in from the bag, not the CSV
    assert osc["k_source"] == "bag" and float(osc["k_test"]) == K
    assert float(osc["d_test"]) == 0.0
    assert [r["pose"] for r in res] == ["P1"] * 4
    assert all(r["pose_source"] == "auto" for r in res)
    assert not any(r.get("spring_note") for r in res), [r.get("spring_note") for r in res]
    assert float(osc["M"]) == pytest.approx(M, rel=0.05)
    assert float(osc["b_robot"]) == pytest.approx(b, rel=0.15)
    assert float(osc["off_axis"]) < 0.1
    for r, Fp in zip(res[1:], forces):
        assert r["has_wrench"] == "True" and r["force_source"] == "wrench"
        assert abs(float(r["F_measured"])) == pytest.approx(Fp, rel=0.05)
        # the balance in the same bag, read on its own for the cross-check
        assert float(r["bal_F"]) == pytest.approx(float(r["F_measured"]), rel=0.08)
    assert len(list((out / "plots").glob("*.png"))) == 4

    impedance_id.main(["summary", str(out / "results.csv")])
    with open(out / "step1_summary.csv", newline="") as fh:
        s1 = list(csv.DictReader(fh))
    assert len(s1) == 1
    s = s1[0]
    assert float(s["b_pull"]) == pytest.approx(b, rel=0.10)
    assert float(s["Fc_pull"]) == pytest.approx(1.0, abs=0.3)
    assert float(s["ft_M"]) == pytest.approx(M, rel=0.15)
    assert float(s["ft_b"]) == pytest.approx(b, rel=0.15)
    assert s["osc_vs_ft_M_ok"] == "yes"
    assert int(s["n_balance"]) == 3 and s["balance_vs_ft_ok"] == "yes"


def test_end_to_end_spring_balance_without_wrist_sensor(tmp_path):
    """A robot with no wrist sensor (Gen2/Gen3 style) and the camera balance
    in the cord: breakaway and pull forces come from the bag, force_n blank."""
    pytest.importorskip("rosbag2_py")
    M, b, Fc = 1.5, 20.0, 1.5
    forces = (3.0, 4.5, 6.0)
    segs, off = [], 0.0
    # breakaway: pull rises 1 N/s, the hand stops just past breaking free
    tb_, xb_, _, fb_ = simulate(M, b, Fc=Fc, F=lambda tt: min(tt, 1.6), T=3.0, noise=5e-5)
    segs.append((off, tb_, xb_, fb_))
    off += 4.0
    for Fp in forces:
        tp, xp, _, fp = simulate(M, b, Fc=Fc, F=lambda tt, Fp=Fp: Fp * _ramp(tt, 0.5, 1.1),
                                 T=4.0, noise=5e-5)
        segs.append((off, tp, xp, fp))
        off += 5.0
    bag = tmp_path / "balance_bag"
    _write_ur3e_bag(bag, segs, wrench=False, balance=True)

    seg_csv = tmp_path / "segments.csv"
    with open(seg_csv, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(impedance_id.SEGMENT_COLUMNS)
        wr.writerow([bag.name, "ur3e", "", "breakaway", 0.0, 2.9, "", "", "", "", ""])
        for i in range(3):
            s0 = 4.0 + 5.0 * i
            wr.writerow([bag.name, "ur3e", "", "pull", s0, s0 + 3.9, "", "", "", "", ""])

    out = tmp_path / "res"
    impedance_id.main(["fit", str(seg_csv), "--out", str(out)])
    with open(out / "results.csv", newline="") as fh:
        res = list(csv.DictReader(fh))
    assert all(not r.get("error") for r in res), [r.get("error") for r in res]
    assert all(r["force_source"] == "balance" and r["has_wrench"] == "False" for r in res)
    assert not any(r.get("ft_M") for r in res)        # too slow for the force regression
    assert float(res[0]["Fs_measured"]) == pytest.approx(Fc, rel=0.10)
    for r, Fp in zip(res[1:], forces):
        assert abs(float(r["F_measured"])) == pytest.approx(Fp, rel=0.08)

    impedance_id.main(["summary", str(out / "results.csv")])
    with open(out / "step1_summary.csv", newline="") as fh:
        (s,) = list(csv.DictReader(fh))
    assert float(s["Fs_N"]) == pytest.approx(Fc, rel=0.10)
    assert float(s["b_pull"]) == pytest.approx(b, rel=0.10)
    assert float(s["Fc_pull"]) == pytest.approx(Fc, abs=0.3)


def test_overview_drafts_segments(tmp_path):
    pytest.importorskip("rosbag2_py")
    t, x, _, _ = simulate(1.5, 5.0, 80.0, x0=0.03, hold_until=0.5, T=5.0, noise=5e-5)
    bag = tmp_path / "ur3e_overview"
    _write_ur3e_bag(bag, [(0.0, t, x, None)])
    out = tmp_path / "ov"
    impedance_id.main(["overview", str(bag), "--robot", "ur3e", "--out", str(out)])
    with open(out / "ur3e_overview_segments.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert float(rows[0]["start"]) < 0.6 < float(rows[0]["end"])
    assert (out / "ur3e_overview_overview.png").exists()


# ── Test labels ───────────────────────────────────────────────────────────────

def test_parse_label():
    assert impedance_id.parse_label("pull 5N +x") == {
        "notes": "pull 5N +x", "test": "pull", "force_n": "5", "axis_dir": "x"}
    assert impedance_id.parse_label("Breakaway 4.5 N -y") == {
        "notes": "Breakaway 4.5 N -y", "test": "breakaway", "force_n": "4.5", "axis_dir": "-y"}
    assert impedance_id.parse_label("stability K80 D2 run 3") == {
        "notes": "stability K80 D2 run 3", "test": "stability", "k_test": "80", "d_test": "2"}
    # not a test name: notes only; "N" inside words doesn't count as newtons
    assert impedance_id.parse_label("adjust cord, Nothing else") == {
        "notes": "adjust cord, Nothing else"}
    # a leading "label" (as recorded on 2026-11-30) is dropped; spelled-out directions
    assert impedance_id.parse_label("label breakaway 2: negative y") == {
        "notes": "breakaway 2: negative y", "test": "breakaway", "axis_dir": "-y"}


def test_end_markers():
    assert impedance_id.is_end_marker("label breakaway 2-done")
    assert impedance_id.is_end_marker("breakaway 2: negative y done (minimal movement at 5N)")
    assert impedance_id.is_end_marker("") and impedance_id.is_end_marker("label ")
    assert not impedance_id.is_end_marker("label drift 1")


def test_label_bursts_skips_unlabeled_moves():
    wins = [(1.0, 2.0), (3.0, 4.0), (6.0, 7.0), (9.0, 10.0)]
    # a label before burst 1; burst 2 (the move back) ends before the next
    # label, so it gets none; two labels before burst 3 (the later wins);
    # one sent during burst 4 (a hold merged into the move back) still
    # counts; the end marker after it is ignored
    labels = ["drift", "old", "pull 3N", "osc", "osc done"]
    got = impedance_id.label_bursts(wins, [0.5, 4.5, 5.5, 9.5, 9.8], labels)
    assert [labels[k] if k is not None else None for k in got] == \
        ["drift", None, "pull 3N", "osc"]
    # a label whose next burst is a minute later: that test didn't move
    assert impedance_id.label_bursts([(70.0, 72.0)], [5.0], ["drift"]) == [None]


def test_unmatched_label_rows_for_tests_that_never_moved():
    labels_t = [10.0, 14.0, 30.0, 31.0]
    labels = ["breakaway +y", "breakaway done", "pull 5N", "note to self"]
    rows = impedance_id.unmatched_label_rows(labels_t, labels, used={2}, t_end=100.0)
    # breakaway: from just before its label to the next label (the end
    # marker); pull was used by a burst; "note to self" isn't a test
    assert rows == [(9.5, 14.0, 0)]


def test_overview_fills_tests_from_labels(tmp_path):
    pytest.importorskip("rosbag2_py")
    t, x, _, _ = simulate(1.5, 5.0, 80.0, x0=0.03, hold_until=0.5, T=5.0, noise=5e-5)
    bag = tmp_path / "ur3e_labels"
    _write_ur3e_bag(bag, [(0.0, t, x, None), (6.0, t, x, None)],
                    labels=[(0.2, "oscillation K80 D0"), (6.2, "stability K112 D2")])
    out = tmp_path / "ov"
    impedance_id.main(["overview", str(bag), "--robot", "ur3e", "--out", str(out)])
    with open(out / "ur3e_labels_segments.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [(r["test"], r["k_test"], r["d_test"], r["notes"]) for r in rows] == [
        ("oscillation", "80", "0", "oscillation K80 D0"),
        ("stability", "112", "2", "stability K112 D2")]


def test_breakaway_that_never_moves_from_bag(tmp_path):
    """Labeled breakaways where the arm doesn't move (UR3e at 5 N on
    2026-11-30): overview still drafts a row from the label, and fit/summary
    report Fs as above the largest force applied."""
    pytest.importorskip("rosbag2_py")
    t = np.arange(0.0, 6.0, DT)
    x = RNG.normal(0, 2e-5, len(t))                     # holding still
    f = np.array([4.0 * _ramp(ti, 1.0, 4.0, rise=1.5) for ti in t])   # to 4 N, no slip
    bag = tmp_path / "ur3e_stuck"
    _write_ur3e_bag(bag, [(0.0, t, x, f)], wrench=False, balance=True,
                    labels=[(0.6, "label breakaway +y"), (5.0, "label breakaway done")])
    out = tmp_path / "res"
    impedance_id.main(["overview", str(bag), "--robot", "ur3e", "--out", str(out)])
    with open(out / "ur3e_stuck_segments.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    r = rows[0]
    assert (r["test"], r["axis"], float(r["start"]), float(r["end"])) == ("breakaway", "y", 0.1, 5.0)
    assert r["notes"].endswith("[no motion]")

    impedance_id.main(["fit", str(out / "ur3e_stuck_segments.csv"), "--out", str(out)])
    with open(out / "results.csv", newline="") as fh:
        (res,) = list(csv.DictReader(fh))
    assert res["moved"] == "False"
    assert float(res["F_max_no_break"]) == pytest.approx(4.0, rel=0.05)
    impedance_id.main(["summary", str(out / "results.csv")])
    with open(out / "step1_summary.csv", newline="") as fh:
        (s1,) = list(csv.DictReader(fh))
    assert float(s1["Fs_above_N"]) == pytest.approx(4.0, rel=0.05)
    assert s1["Fs_N"] == ""
