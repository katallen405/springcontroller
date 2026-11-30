"""Synthetic-image tests for spring_balance_vision (no camera, no ROS)."""

import cv2
import numpy as np
import pytest

from springcontroller.spring_balance_vision import (
    Calibration, Tracker, capture_template, read_balance, round_sig)


def make_scale(pointer_t, shift=(0, 0), tilt_deg=0.0, mirror=False):
    """White face, black slot from y=100 (0 N) to y=400 (5 N), red tab."""
    img = np.full((600, 400, 3), 120, np.uint8)
    cv2.rectangle(img, (150, 60), (250, 460), (150, 130, 40), -1)  # teal body
    cv2.rectangle(img, (165, 75), (235, 445), (155, 152, 151), -1)  # face
    cv2.rectangle(img, (195, 95), (205, 405), (30, 30, 35), -1)     # slot
    for i in range(11):                                              # ticks
        y = 100 + 30 * i
        cv2.line(img, (215, y), (228, y), (40, 40, 40), 1)
    py = int(round(100 + 300 * pointer_t))
    cv2.rectangle(img, (192, py - 2), (208, py + 2), (90, 90, 220), -1)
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
