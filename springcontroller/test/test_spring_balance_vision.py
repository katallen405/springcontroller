"""Synthetic-image tests for spring_balance_vision (no camera, no ROS)."""

import cv2
import numpy as np
import pytest

from springcontroller.spring_balance_vision import (
    Calibration, FeatureTracker, Tracker, capture_reference,
    capture_template, read_balance, round_sig)


def make_scale(pointer_t, shift=(0, 0), tilt_deg=0.0, mirror=False,
               tab_half=2):
    """White face, black slot from y=100 (0 N) to y=400 (5 N), red tab."""
    img = np.full((600, 400, 3), 120, np.uint8)
    cv2.rectangle(img, (150, 60), (250, 460), (150, 130, 40), -1)  # teal body
    cv2.rectangle(img, (165, 75), (235, 445), (155, 152, 151), -1)  # face
    cv2.rectangle(img, (195, 95), (205, 405), (30, 30, 35), -1)     # slot
    for i in range(11):                                              # ticks
        y = 100 + 30 * i
        cv2.line(img, (215, y), (228, y), (40, 40, 40), 1)
        cv2.putText(img, f"{i / 2:g}", (212, y + 4),                 # N
                    cv2.FONT_HERSHEY_PLAIN, 0.8, (40, 40, 40), 1)
        cv2.putText(img, str(50 * i), (168, y + 4),                  # g
                    cv2.FONT_HERSHEY_PLAIN, 0.7, (40, 40, 40), 1)
    cv2.putText(img, "SPRING", (172, 82), cv2.FONT_HERSHEY_PLAIN, 0.9,
                (40, 40, 40), 1)
    cv2.putText(img, "BALANCE", (168, 94), cv2.FONT_HERSHEY_PLAIN, 0.9,
                (40, 40, 40), 1)
    py = int(round(100 + 300 * pointer_t))
    cv2.rectangle(img, (192, py - tab_half), (208, py + tab_half),
                  (90, 90, 220), -1)
    M = cv2.getRotationMatrix2D((200, 250), tilt_deg, 1.0)
    M[:, 2] += shift
    img = cv2.warpAffine(img, M, (400, 600), borderValue=(120, 120, 120))
    if mirror:
        img = img[:, ::-1].copy()
    return img


def cal_for(img, tilt_deg=0.0, mirror=False):
    M = cv2.getRotationMatrix2D((200, 250), tilt_deg, 1.0)
    p = lambda x, y: tuple(M @ np.array([x, y, 1.0]))  # noqa: E731
    p0, p1 = p(200, 100), p(200, 400)
    if mirror:
        p0, p1 = (399 - p0[0], p0[1]), (399 - p1[0], p1[1])
    cal = Calibration(p0=p0, p1=p1, full_scale=5.0,
                      image_size=(img.shape[1], img.shape[0]))
    capture_template(cal, img)
    return cal


@pytest.mark.parametrize("t", [0.0, 0.13, 0.5, 0.87, 1.0])
def test_reads_pointer(t):
    img = make_scale(t)
    r = read_balance(img, cal_for(make_scale(0.0)))
    assert r.force == pytest.approx(5 * t, abs=0.03)
    assert r.contrast > 25


def test_tilt_and_mirror():
    for tilt, mirror in [(12.0, False), (-8.0, True)]:
        img = make_scale(0.6, tilt_deg=tilt, mirror=mirror)
        cal = cal_for(make_scale(0.0, tilt_deg=tilt, mirror=mirror),
                      tilt, mirror)
        assert read_balance(img, cal).force == pytest.approx(3.0, abs=0.05)


def test_tracker_follows_shift():
    cal = cal_for(make_scale(0.2))
    tr = Tracker(cal)
    img = make_scale(0.4, shift=(25, -18))
    off = tr.update(img)
    assert off == pytest.approx([25, -18], abs=1)
    assert read_balance(img, cal, off).force == pytest.approx(2.0, abs=0.03)


def test_no_pointer_low_contrast():
    img = make_scale(0.5)
    img[..., 2] = img[..., 1]  # remove red
    r = read_balance(img, cal_for(make_scale(0.0)))
    assert r.contrast < 25


def test_save_load_roundtrip(tmp_path):
    cal = cal_for(make_scale(0.0))
    cal.save(str(tmp_path / "c.yaml"), str(tmp_path / "t.png"))
    c2 = Calibration.load(str(tmp_path / "c.yaml"))
    assert c2.p0 == pytest.approx(cal.p0) and c2.p1 == pytest.approx(cal.p1)
    assert c2.template.shape == cal.template.shape


@pytest.mark.parametrize("x, expected", [
    (0.17076086956521752, 0.171), (1.23456, 1.23), (4.9999, 5.0),
    (0.0123456, 0.0123), (-0.04567, -0.0457), (12.345, 12.3), (0.0, 0.0)])
def test_round_sig(x, expected):
    assert round_sig(x, 3) == expected
    assert len(repr(round_sig(x, 3)).replace("-", "").replace(".", "")
               .lstrip("0")) <= 3


@pytest.mark.parametrize("t", [0.1, 0.45, 0.8])
def test_tall_tape_read_at_centre_despite_noise(t):
    """Red tape ~40 px tall makes a redness plateau; the centroid must
    sit at its centre and not wander with noise (peak-picking did)."""
    cal = cal_for(make_scale(0.0))
    rng = np.random.default_rng(0)
    forces = []
    for _ in range(20):
        img = make_scale(t, tab_half=20).astype(np.int16)
        img += rng.integers(-12, 13, img.shape, dtype=np.int16)
        img = np.clip(img, 0, 255).astype(np.uint8)
        forces.append(read_balance(img, cal).force)
    assert np.mean(forces) == pytest.approx(5 * t, abs=0.03)
    assert np.std(forces) < 0.01


def test_tare_offsets_reading_and_persists(tmp_path):
    cal = cal_for(make_scale(0.0))
    unloaded = make_scale(0.04, tab_half=20)   # tape centre below zero tick
    cal.zero_offset = read_balance(unloaded, cal).raw_force
    assert read_balance(unloaded, cal).force == pytest.approx(0.0, abs=1e-9)
    loaded = make_scale(0.54, tab_half=20)
    assert read_balance(loaded, cal).force == pytest.approx(2.5, abs=0.03)
    cal.save(str(tmp_path / "c.yaml"), str(tmp_path / "t.png"))
    assert Calibration.load(str(tmp_path / "c.yaml")).zero_offset == \
        pytest.approx(cal.zero_offset)


def moved(img, angle, scale, shift, size=(900, 900)):
    """The balance image placed in a bigger frame, rotated/scaled/shifted
    about its centre; returns (frame, 2x3 map from original pixels)."""
    M = cv2.getRotationMatrix2D((200, 250), angle, scale)
    M[:, 2] += np.array([450 - 200, 450 - 250]) + np.asarray(shift)
    return (cv2.warpAffine(img, M, size, flags=cv2.INTER_CUBIC,
                           borderValue=(120, 120, 120)), M)


def feature_cal():
    base = make_scale(0.0, tab_half=10)
    frame, M = moved(base, 0, 1.0, (0, 0))
    p0, p1 = M[:, :2] @ [200, 100] + M[:, 2], M[:, :2] @ [200, 400] + M[:, 2]
    cal = Calibration(p0=tuple(p0), p1=tuple(p1), full_scale=5.0,
                      image_size=(900, 900))
    capture_reference(cal, frame)
    return cal


@pytest.mark.parametrize("angle, scale, shift", [
    (0, 1.0, (60, -40)), (35, 0.8, (-80, 30)), (90, 0.7, (0, 0)),
    (-120, 1.2, (40, 60)), (180, 0.9, (-30, -50))])
def test_feature_tracker_follows_balance(angle, scale, shift):
    cal = feature_cal()
    tr = FeatureTracker(cal, min_inliers=8)
    frame, M = moved(make_scale(0.6, tab_half=10), angle, scale, shift)
    pose = tr.update(frame)
    if pose is None:                      # first try is near the last pose;
        tr.last_full_search = -1e9        # then a whole-frame search
        pose = tr.update(frame)
    assert pose is not None, tr.status
    r = read_balance(frame, cal, affine=pose)
    want_p0 = M[:, :2] @ [200, 100] + M[:, 2]   # zero tick, moved
    assert np.linalg.norm(r.p0 - want_p0) < 2.0
    assert r.force == pytest.approx(3.0, abs=0.06)


def test_feature_tracker_reports_missing_balance():
    cal = feature_cal()
    tr = FeatureTracker(cal)
    blank = np.full((900, 900, 3), 120, np.uint8)
    assert tr.update(blank) is None
    assert tr.pose is None


def test_reference_roundtrip(tmp_path):
    cal = feature_cal()
    cal.save(str(tmp_path / "c.yaml"))
    c2 = Calibration.load(str(tmp_path / "c.yaml"))
    assert c2.reference.shape == cal.reference.shape
    assert c2.reference_origin == cal.reference_origin
    assert FeatureTracker(c2).enabled
