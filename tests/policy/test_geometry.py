"""M3 geometry: SimLingo camera, crop, grids, M2 / M5 index conventions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from drivesplit.policy import geometry as G


def simlingo_reference_uv(pt, w=1024, h=512, fov=110.0):
    """SimLingo's own projection (language_labels/utils.py: pos_3d = (y, -z, x) + tvec(0, 2.0, 1.5))."""
    f = w / (2.0 * math.tan(math.radians(fov / 2)))
    x_cam, y_cam, z_cam = pt[1], -pt[2] + 2.0, pt[0] + 1.5
    return f * x_cam / z_cam + w / 2.0, f * y_cam / z_cam + h / 2.0


def test_constants_follow_pinned_simlingo():
    assert G.SIMLINGO_CAMERA_XYZ == (-1.5, 0.0, 2.0)
    assert G.simlingo_crop_height(512) == 359  # int(512 - (512 * 4.8) // 16)
    assert G.DEFAULT_CAMERA.kept_rows == 359
    assert G.SIMLINGO_GRID.n_regions == 128 and G.SIMLINGO_GRID.n_coarse == 512


def test_projection_matches_simlingo_label_code():
    rng = np.random.default_rng(0)
    pts = np.stack([rng.uniform(3, 60, 200), rng.uniform(-15, 15, 200), rng.uniform(0, 6, 200)], -1)
    u, v, _ = G.DEFAULT_CAMERA.project_px(pts)
    for p, uu, vv in zip(pts, u, v):
        ru, rv = simlingo_reference_uv(p)
        assert uu == pytest.approx(ru, abs=1e-9) and vv == pytest.approx(rv, abs=1e-9)


def test_normalised_projection_and_validity():
    un, vn, ok = G.DEFAULT_CAMERA.project(np.array([[20.0, 0.0, 2.0], [-5.0, 0.0, 0.0], [4.0, 0.0, 0.0]]))
    assert ok.tolist() == [True, False, False]  # behind camera; near ground point falls in the cropped bonnet
    assert un[0] == pytest.approx(0.5) and vn[0] == pytest.approx(256.0 / 359.0)  # horizon at camera height


def test_budget_lattice_matches_m5_merge_count():
    from drivesplit.causal.adapters.random_split import merge_count

    for rho in np.linspace(0.25, 1.0, 301):
        k = G.kept_for_budget(rho, 128, 512)
        m5 = 128 - merge_count(512, 128, float(rho))
        assert abs(k - m5) <= 1
        assert abs(G.budget_from_kept(k, 128, 512) - rho) <= 1.5 * 3 / 512 + 1e-12
    for rho in (0.35, 0.5, 0.7, 0.85):
        assert G.kept_for_budget(rho, 128, 512) == 128 - merge_count(512, 128, rho)


def test_tile_major_round_trip_and_m5_block_semantics():
    torch = pytest.importorskip("torch")
    from drivesplit.causal.adapters.random_split import merge_tokens

    grid = G.SIMLINGO_GRID
    rng = np.random.default_rng(1)
    canvas_mask = rng.random(grid.n_regions) < 0.4
    tm = G.canvas_to_tile_major(canvas_mask, grid)
    assert np.array_equal(G.tile_major_to_canvas(tm, grid), canvas_mask)
    # Canvas region (r, c) must be the 2x2 block of LLM tokens at rows 2r..2r+1, cols 2(c%8).. of tile c//8.
    feats = torch.zeros(2, 256, 1)
    r, c = 3, 11
    t, lc = c // 8, c % 8
    for dr in range(2):
        for dc in range(2):
            feats[t, (2 * r + dr) * 16 + 2 * lc + dc, 0] = 1.0
    one = np.zeros(grid.n_regions, dtype=bool)
    one[r * grid.cols + c] = True
    out = merge_tokens(feats, G.canvas_to_tile_major(one, grid))
    assert out.shape[0] == 512 - 3
    assert float(out[:, 0].max()) == 1.0 and float(out[:, 0].sum()) == 1.0  # the merged token holds the four ones


def test_box_projection_and_coverage():
    corners = G.box_corners((20.0, 0.0, 0.0), (0.3, 0.3, 0.9), 0.0, anchor="bottom")
    assert corners[:, 2].min() == pytest.approx(0.0) and corners[:, 2].max() == pytest.approx(1.8)
    cen = G.box_corners((20.0, 0.0, 0.9), (0.3, 0.3, 0.9), 0.0, anchor="center")
    assert np.allclose(np.sort(cen[:, 2]), np.sort(corners[:, 2]))
    box = G.project_box(corners)
    assert box is not None and box[0] < 0.5 < box[2]
    cov = G.box_region_coverage(box, G.SIMLINGO_GRID)
    assert cov.sum() == pytest.approx(1.0) and (cov >= 0).all()
    assert G.project_box(G.box_corners((-10.0, 0.0, 0.0), (1, 1, 1), 0.0)) is None
    with pytest.raises(ValueError):
        G.box_corners((0, 0, 0), (1, 1, 1), 0.0, anchor="top")


def test_region_grid_from_canvas_pads_like_m2():
    g = G.RegionGrid.from_canvas(224, 448, n_tiles=2)
    assert (g.rows, g.cols, g.coarse_hw) == (4, 8, (8, 16))
    assert G.RegionGrid.from_canvas(230, 450).rows == 5
