"""M3 <-> M5 bridge on M5's tiny CPU SimLingo (real SimLingo classes, random weights)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("hydra")
pytest.importorskip("pytorch_lightning")

from drivesplit.causal.adapters.simlingo_adapter import SimLingoAdapter  # noqa: E402
from drivesplit.policy.budget_policy import BudgetPolicy, PixelStatsRegionEncoder  # noqa: E402
from drivesplit.policy.m5_bridge import (  # noqa: E402
    PolicyMaskAdapter,
    PolicySplitAdapter,
    block_grid,
    image_slots,
    m5_cell_adapter_factory,
    policy_merge_mask,
)
from tests.causal import simlingo_fakes as F  # noqa: E402

TP, TPN = (10.0, 0.5), (20.0, -1.0)


@pytest.fixture(scope="module")
def tiny():
    return F.build_tiny_simlingo(seed=0)


def _vanilla(tiny, route_as="command"):
    model, tok = tiny
    return SimLingoAdapter(model, tok, F.get_conv_template, device="cpu", dtype=torch.float32,
                           num_image_tokens=F.NUM_IMAGE_TOKENS, max_new_tokens=6, route_as=route_as)


def _tiles(seed=0):
    return torch.randn(F.N_TILES, 3, F.TILE_HW, F.TILE_HW, generator=torch.Generator().manual_seed(seed))


def _policy():
    torch.manual_seed(0)
    enc = PixelStatsRegionEncoder(region_px=F.TILE_HW)  # one region per tile = one 2x2 block of the tiny model
    return BudgetPolicy(in_dim=enc.out_dim, base_num_tokens=F.NUM_IMAGE_TOKENS, head_dim=16, num_heads=2, num_layers=1,
                        encoder=enc)


def test_block_grid():
    g = block_grid(512, 2)
    assert (g.rows, g.cols, g.n_tiles) == (8, 16, 2)
    assert (block_grid(F.NUM_IMAGE_TOKENS, 2).rows, block_grid(F.NUM_IMAGE_TOKENS, 2).cols) == (1, 2)
    with pytest.raises(ValueError):
        block_grid(6, 2)


def test_mask_adapter_without_merges_is_vanilla_bitwise(tiny):
    van = _vanilla(tiny)
    pm = PolicyMaskAdapter.from_adapter(van)
    kw = {"speed": 5.0, "target_point": TP, "target_point_next": TPN, "command": 1, "next_command": 4}
    a = van.generate(van.prepare_tiles("f", _tiles(), **kw))
    b = pm.generate(pm.prepare_tiles("f", _tiles(), **kw))
    assert a.token_ids == b.token_ids and np.allclose(a.action.q_p, b.action.q_p) and np.allclose(a.action.q_w, b.action.q_w)


def test_mask_adapter_rebuilds_prompt_for_any_count(tiny):
    pm = PolicyMaskAdapter.from_adapter(_vanilla(tiny))
    prep = pm.prepare_tiles("f", _tiles(), speed=5.0, target_point=TP, target_point_next=TPN, command=1)
    assert image_slots(pm, prep) == F.NUM_IMAGE_TOKENS
    for mask, n_tok in (([True, False], 5), ([True, True], 2), ([False, False], 8)):
        r = pm.generate(prep, split_mask=np.array(mask))
        assert r.n_tokens_llm == n_tok
        r2 = pm.teacher_force(prep, token_ids=r.token_ids, split_mask=np.array(mask))
        assert np.allclose(r.action.q_p, r2.action.q_p, atol=1e-6)  # injection check holds under merges
    with pytest.raises(ValueError):
        pm.generate(prep, split_mask=np.array([True]))


def test_policy_split_adapter_exact_budget_and_free_mask(tiny):
    van = _vanilla(tiny)
    pol = _policy()
    ad = PolicySplitAdapter.from_adapter(van, policy=pol, rho=0.7)
    assert ad.n_merged == 1 and ad.grid.n_regions == 2
    prep = ad.prepare_tiles("f", _tiles(), speed=5.0, target_point=TP, target_point_next=TPN, command=2)
    assert prep.split_mask.sum() == 1
    r = ad.generate(prep)
    assert r.n_tokens_llm == F.NUM_IMAGE_TOKENS - 3
    assert np.array_equal(ad.free_mask(prep, salt=5), prep.split_mask)
    with pytest.raises(NotImplementedError):
        ad.draw_mask("f")
    fac = m5_cell_adapter_factory(pol)
    cell = type("Cell", (), {"model": "random_split", "rho": 0.7})()
    assert isinstance(fac(van, cell), PolicySplitAdapter)
    cell.model = "vanilla"
    assert fac(van, cell) is van


def test_policy_merge_mask_modes(tiny):
    van = _vanilla(tiny)
    pol = _policy()
    prep = PolicyMaskAdapter.from_adapter(van).prepare_tiles("f", _tiles(), speed=3.0, target_point=TP,
                                                             target_point_next=TPN, command=4)
    g = block_grid(F.NUM_IMAGE_TOKENS, 2)
    assert policy_merge_mask(pol, prep, 1.0, g, mode="exact").sum() == 0
    assert policy_merge_mask(pol, prep, 0.25, g, mode="exact").sum() == 2
    assert policy_merge_mask(pol, prep, 0.5, g, n_keep=1).sum() == 1
    no_enc = BudgetPolicy(in_dim=4, base_num_tokens=8, head_dim=8, num_heads=2, num_layers=1)
    with pytest.raises(ValueError):
        policy_merge_mask(no_enc, prep, 0.5, g)


def test_simlingo_drift_task_reward(tiny, tmp_path):
    import cv2

    from drivesplit.causal.data import FrameRecord
    from drivesplit.policy.rewards import SimLingoDriftTask

    recs = []
    for i in range(3):
        p = tmp_path / f"{i:04d}.png"
        cv2.imwrite(str(p), np.random.default_rng(i).integers(0, 256, size=(512, 1024, 3), dtype=np.uint8))
        recs.append(FrameRecord(frame_id=f"S/R{i}/{i:04d}", scenario="S", route=f"R{i}", frame=i, rgb_path=p, speed=4.0,
                                target_point=(12.0, -3.0), target_point_next=(25.0, -9.0), command=1, commentary="c",
                                commentary_template="t", decision_lon="", decision_lat="", next_command=4))
    van = _vanilla(tiny)
    enc = PixelStatsRegionEncoder(region_px=448)  # SimLingo tiles are 448 px; tiny model: one block per tile
    task = SimLingoDriftTask(van, recs, enc, device="cpu")
    assert task.feature_dim == enc.out_dim and task.grid.n_regions == 2 and len(task) == 3
    b = task.batch([0, 2])
    assert b.region_tokens.shape == (2, 2, enc.out_dim) and b.command.tolist() == [1, 1]
    r_keep = task.reward(b, np.ones((2, 2), dtype=bool))
    assert np.allclose(r_keep, 0.0)  # nothing merged: identical to dense
    r_merge = task.reward(b, np.zeros((2, 2), dtype=bool))
    assert (r_merge <= 0).all()
    with pytest.raises(ValueError):
        SimLingoDriftTask(_vanilla(tiny, route_as="target_point"), recs, enc, device="cpu")
