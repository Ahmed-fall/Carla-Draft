"""M3 vision-only command / speed prior and the route-only corridor."""

from __future__ import annotations

import numpy as np
import pytest

from drivesplit.policy import command_prior as P
from drivesplit.policy.corridor_projector import CorridorConfig, project_stopping_corridor
from drivesplit.policy.geometry import SIMLINGO_GRID


def grid(p):
    return p.reshape(SIMLINGO_GRID.rows, SIMLINGO_GRID.cols)


def test_shape_bounds_and_road_band():
    p = P.build_command_prior(8.0, P.CMD_FOLLOW)
    assert p.shape == (128,) and p.dtype == np.float32
    assert p.max() == pytest.approx(1.0) and p.min() >= 0.0
    g = grid(p)
    assert g[:2].max() == 0.0  # the sky above the light band gets nothing
    assert g[5:, 6:10].min() > 0.9  # road ahead, centre columns, horizon and below


def test_left_and_right_are_mirror_images():
    for left, right in ((P.CMD_LEFT, P.CMD_RIGHT), (P.CMD_LANE_LEFT, P.CMD_LANE_RIGHT)):
        pl = grid(P.build_command_prior(6.0, left, 20.0))
        pr = grid(P.build_command_prior(6.0, right, 20.0))
        # exact mirror up to points that fall on a cell border (floor puts u = 0.5 in column 8, its mirror in 7)
        assert np.abs(pl - pr[:, ::-1]).max() <= 0.15 and np.abs(pl - pr[:, ::-1]).mean() < 0.01
        assert not np.allclose(pl, pr)


def test_turn_moves_mass_to_its_side():
    straight = grid(P.build_command_prior(6.0, P.CMD_STRAIGHT, 20.0))
    left = grid(P.build_command_prior(6.0, P.CMD_LEFT, 20.0))
    right = grid(P.build_command_prior(6.0, P.CMD_RIGHT, 20.0))
    assert left[:, :6].sum() > straight[:, :6].sum() and right[:, 10:].sum() > straight[:, 10:].sum()


def test_far_junction_falls_back_to_corridor_and_unknown_commands():
    far = P.build_command_prior(8.0, P.CMD_LEFT, 500.0)
    assert np.allclose(far, P.build_command_prior(8.0, P.CMD_FOLLOW))
    assert P.command_id(None) == 0 and P.command_id(-1) == 0 and P.command_id(7) == 0 and P.command_id("3") == 3
    assert P.build_command_prior(8.0, None).shape == (128,)


def test_lookahead_monotone_and_clamped():
    cfg = P.CommandPriorConfig()
    vals = [P.stopping_lookahead_m(v, cfg) for v in (0, 5, 10, 20, 40)]
    assert vals == sorted(vals) and vals[0] == cfg.min_lookahead_m and vals[-1] == cfg.max_lookahead_m


def test_dist_from_target_matches_simlingo_prompt_rule():
    assert P.dist_to_command_from_target((9.7, -0.01)) == 9.0
    assert P.dist_to_command_from_target((23.6, 18.51)) == float(int(np.linalg.norm([23.6, 18.51])))
    assert P.dist_to_command_from_target(None) is None


def test_tensor_wrappers_batch():
    torch = pytest.importorskip("torch")
    out = P.command_prior_tensor(torch.tensor([3.0, 9.0]), torch.tensor([1, 4]), torch.tensor([20.0, float("nan")]))
    assert out.shape == (2, 128)
    assert torch.allclose(out[0], torch.as_tensor(P.build_command_prior(3.0, 1, 20.0)))
    assert torch.allclose(out[1], torch.as_tensor(P.build_command_prior(9.0, 4, None)))
    r = P.route_prior_tensor(torch.tensor([8.0]), torch.tensor([[[15.0, -3.0], [30.0, -12.0]]]))
    assert r.shape == (1, 128) and float(r.max()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        P.command_prior_tensor(torch.tensor([1.0, 2.0]), torch.tensor([1]))


def test_route_prior_follows_target_points():
    left = grid(P.build_route_prior(8.0, [(15.0, -6.0), (30.0, -14.0)]))
    right = grid(P.build_route_prior(8.0, [(15.0, 6.0), (30.0, 14.0)]))
    assert left[:, :6].sum() > right[:, :6].sum() and right[:, 10:].sum() > left[:, 10:].sum()


def test_corridor_projector_uses_simlingo_camera():
    cfg = CorridorConfig()
    assert tuple(cfg.cam_pos_xyz) == (-1.5, 0.0, 2.0) and cfg.camera().kept_rows == 359
    m = np.asarray(project_stopping_corridor(12.0, [(15.0, 0.0), (30.0, 2.0)], grid_hw=(8, 16)))
    assert m.shape == (8, 16) and m.max() == pytest.approx(1.0) and m[:2].max() == 0.0
