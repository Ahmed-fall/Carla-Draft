"""Vision (drivesplit/causal/vision.py) and ego (drivesplit/causal/ego.py) interventions."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from drivesplit.causal import ego, vision
from drivesplit.causal.adapters.base import Prepared


def _img(seed=0, h=6, w=8):
    return np.random.default_rng(seed).integers(0, 256, size=(h, w, 3), dtype=np.uint8)


# ------------------------------------------------------------------ uint8 corruptions


def test_noise_is_seeded_clipped_uint8():
    img = _img()
    a = vision.gaussian_noise(img, 30, np.random.default_rng(42))
    b = vision.gaussian_noise(img, 30, np.random.default_rng(42))
    c = vision.gaussian_noise(img, 30, np.random.default_rng(43))
    assert a.dtype == np.uint8 and a.shape == img.shape
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert not np.array_equal(a, img)
    # clipping: an all-white image cannot go above 255
    w = vision.gaussian_noise(np.full((50, 50, 3), 255, np.uint8), 50, np.random.default_rng(0))
    assert w.max() == 255 and w.min() < 255


def test_noise_std_close_to_sigma():
    img = np.full((200, 200, 3), 128, np.uint8)
    out = vision.gaussian_noise(img, 30, np.random.default_rng(0)).astype(float) - 128
    assert abs(out.std() - 30) < 1.0


def test_fog_blends_towards_fog_colour():
    img = np.zeros((2, 2, 3), np.uint8)
    np.testing.assert_array_equal(vision.fog(img, 0.3), np.full((2, 2, 3), round(0.3 * 255), np.uint8))
    img = np.full((2, 2, 3), 100, np.uint8)
    np.testing.assert_array_equal(vision.fog(img, 0.7, colour=200), np.full((2, 2, 3), 170, np.uint8))
    with pytest.raises(ValueError):
        vision.fog(img, 1.5)


def test_darken():
    img = np.array([[[100, 255, 1]]], np.uint8)
    np.testing.assert_array_equal(vision.darken(img, 0.4), np.array([[[40, 102, 0]]], np.uint8))


def test_inputs_must_be_uint8_hwc():
    with pytest.raises(ValueError):
        vision.darken(np.zeros((2, 2, 3), np.float32))
    with pytest.raises(ValueError):
        vision.darken(np.zeros((2, 2), np.uint8))


def test_corruption_registry_matches_section_5():
    assert set(vision.CORRUPTIONS) == {"NOISE_30", "NOISE_50", "FOG_0.3", "FOG_0.7", "DARK"}
    img = _img()
    for name in vision.CORRUPTIONS:
        out = vision.apply_corruption(name, img, np.random.default_rng(42))
        assert out.shape == img.shape and out.dtype == np.uint8
    with pytest.raises(KeyError):
        vision.apply_corruption("BLUR", img, np.random.default_rng(42))


# ------------------------------------------------------------------ CAM_BLANK


def _prep(speed=5.0):
    return Prepared(
        frame_id="f0",
        pixel_values=torch.randn(1, 1, 2, 3, 4, 4),
        prompt_ids=torch.tensor([[1, 2, 3]]),
        placeholder_values=[{7: np.zeros((2, 2))}],
        query="q",
        speed_rounded=speed,
        target_points=np.array([[1.0, 2.0], [3.0, 4.0]]),
        split_mask="mask",
    )


def test_cam_blank_zeroes_all_tiles_and_keeps_the_rest():
    p = _prep()
    b = vision.cam_blank(p)
    assert torch.count_nonzero(b.pixel_values) == 0
    assert b.pixel_values.shape == p.pixel_values.shape and b.pixel_values.dtype == p.pixel_values.dtype
    assert b.prompt_ids is p.prompt_ids and b.query == p.query and b.split_mask == "mask"
    assert torch.count_nonzero(p.pixel_values) > 0  # original untouched


# ------------------------------------------------------------------ ego swaps


class RecordingAdapter:
    """Stands in for SimLingoAdapter.prepare_tiles and records the call."""

    def __init__(self):
        self.calls = []

    def prepare_tiles(self, frame_id, tiles, *, speed, target_point, target_point_next):
        self.calls.append(dict(frame_id=frame_id, tiles=tiles, speed=speed, tp=target_point, tpn=target_point_next))
        return Prepared(
            frame_id=frame_id,
            pixel_values=tiles.unsqueeze(0).unsqueeze(0),
            prompt_ids=torch.tensor([[9]]),
            placeholder_values=[{7: np.asarray([target_point, target_point_next])}],
            query=f"speed {round(speed, 1)}",
            speed_rounded=round(speed, 1),
            target_points=np.asarray([target_point, target_point_next], dtype=float),
        )


def test_swap_speed_rebuilds_prompt_and_keeps_image_and_target_points():
    p, ad = _prep(speed=5.0), RecordingAdapter()
    out = ego.swap_speed(ad, p, donor_speed=9.04)
    call = ad.calls[0]
    assert call["speed"] == 9.04
    assert torch.equal(call["tiles"], p.pixel_values[0, 0])
    np.testing.assert_array_equal(call["tp"], [1.0, 2.0])
    np.testing.assert_array_equal(call["tpn"], [3.0, 4.0])
    assert out.speed_rounded == 9.0 and out.split_mask == "mask"


def test_swap_target_points_keeps_speed():
    p, ad = _prep(speed=5.0), RecordingAdapter()
    out = ego.swap_target_points(ad, p, [[10.0, -1.0], [20.0, -2.0]], speed=5.03)
    call = ad.calls[0]
    assert call["speed"] == 5.03
    np.testing.assert_array_equal(out.target_points, [[10.0, -1.0], [20.0, -2.0]])


def test_swap_target_points_shape_checked():
    with pytest.raises(ValueError):
        ego.swap_target_points(RecordingAdapter(), _prep(), [[1.0, 2.0]], speed=5.0)


def test_speed_donor_rule():
    assert ego.speed_gap_ok(0.0, 3.0) and ego.speed_gap_ok(8.0, 4.5)
    assert not ego.speed_gap_ok(5.0, 7.9)
