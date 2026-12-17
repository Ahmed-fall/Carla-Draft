"""Random-split stub (handoff Phase 1 item 4): random 2x2 merges of LLM image tokens at matched rho."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("hydra")
pytest.importorskip("pytorch_lightning")

from drivesplit.causal.adapters import random_split as RS  # noqa: E402
from drivesplit.causal.adapters.simlingo_adapter import SimLingoAdapter  # noqa: E402

from . import simlingo_fakes as F  # noqa: E402

TP, TPN = (10.0, 0.5), (20.0, -1.0)


def test_merge_tokens_order_and_values():
    feats = torch.arange(16, dtype=torch.float32).reshape(1, 16, 1)  # 1 tile, 4x4 grid
    out = RS.merge_tokens(feats, np.array([True, False, False, False]))
    assert out.shape == (13, 1)
    assert out[0, 0].item() == pytest.approx((0 + 1 + 4 + 5) / 4)
    assert out[1:, 0].tolist() == [2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    assert torch.equal(RS.merge_tokens(feats, np.zeros(4, bool)), feats[0])


def test_budget():
    assert RS.merge_count(512, 128, 1.0) == 0
    m = RS.merge_count(512, 128, 0.5)
    assert m == 85 and 512 - 3 * m == 257
    assert RS.merge_count(512, 128, 0.25) == 128
    with pytest.raises(ValueError):
        RS.merge_count(512, 128, 0.2)


@pytest.fixture(scope="module")
def tiny():
    return F.build_tiny_simlingo(seed=0)


def _adapters(tiny, rho, seed=42):
    model, tok = tiny
    kw = dict(device="cpu", dtype=torch.float32, num_image_tokens=F.NUM_IMAGE_TOKENS, max_new_tokens=8)
    return (SimLingoAdapter(model, tok, F.get_conv_template, **kw),
            RS.RandomSplitAdapter(model, tok, F.get_conv_template, rho=rho, seed=seed, **kw))


def _tiles(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(F.N_TILES, 3, F.TILE_HW, F.TILE_HW, generator=g)


def test_rho_one_equals_vanilla_bitwise(tiny):
    van, rs = _adapters(tiny, 1.0)
    pv = van.prepare_tiles("f", _tiles(), speed=5.0, target_point=TP, target_point_next=TPN)
    pr = rs.prepare_tiles("f", _tiles(), speed=5.0, target_point=TP, target_point_next=TPN)
    a, b = van.generate(pv), rs.generate(pr)
    assert a.token_ids == b.token_ids and a.text == b.text
    assert np.array_equal(a.action.q_p, b.action.q_p) and np.array_equal(a.action.q_w, b.action.q_w)
    ta, tb = van.teacher_force(pv, "xy"), rs.teacher_force(pr, "xy")
    assert np.array_equal(ta.action.q_p, tb.action.q_p)


def test_reduced_rho_prompt_tokens_and_mask(tiny):
    _, rs = _adapters(tiny, 0.6)  # 8 tokens, 2 blocks -> m = round((8 - 4.8) / 3) = 1 -> 5 tokens
    assert rs.num_image_tokens == 5 and rs.n_merged == 1
    p = rs.prepare_tiles("f", _tiles(), speed=5.0, target_point=TP, target_point_next=TPN)
    assert p.query.count("<IMG_CONTEXT>") == 5
    assert p.split_mask.sum() == 1 and p.split_mask.shape == (2,)
    r = rs.generate(p)
    assert r.n_tokens_llm == 5 and r.split_mask is not None
    assert r.n_tokens_vit == F.N_TILES * 1025  # post-ViT merging: the encoder saw every patch (D5d)
    assert rs.realized_rho == pytest.approx(5 / 8)


def test_mask_is_seeded_per_frame(tiny):
    _, rs = _adapters(tiny, 0.6)
    masks = {f: tuple(rs.draw_mask(f)) for f in ("a", "b", "c", "d", "e", "f")}
    assert masks["a"] == tuple(rs.draw_mask("a"))
    assert len(set(masks.values())) == 2  # both possible single-block masks occur
    assert tuple(rs.draw_mask("a", salt=1)) in {(True, False), (False, True)}


def test_split_mask_override_changes_features(tiny):
    _, rs = _adapters(tiny, 0.6)
    p = rs.prepare_tiles("f", _tiles(), speed=5.0, target_point=TP, target_point_next=TPN)
    other = ~p.split_mask
    a = rs.teacher_force(p, "xy")
    b = rs.teacher_force(p, "xy", split_mask=other)
    assert not np.array_equal(a.action.q_p, b.action.q_p)
    assert np.array_equal(b.split_mask, other)
    with pytest.raises(ValueError):
        rs.teacher_force(p, "xy", split_mask=np.array([True, True]))  # wrong merge count


def test_free_mask_is_a_fresh_draw_per_salt(tiny):
    _, rs = _adapters(tiny, 0.6)
    p = rs.prepare_tiles("f", _tiles(), speed=5.0, target_point=TP, target_point_next=TPN)
    assert np.array_equal(rs.free_mask(p, 101), rs.draw_mask("f", 101))
    assert rs.free_mask(p, 101).sum() == rs.n_merged


def test_from_adapter_shares_the_loaded_model(tiny):
    van, direct = _adapters(tiny, 0.6)
    rs = RS.RandomSplitAdapter.from_adapter(van, rho=0.6, seed=42)
    assert rs.model is van.model and rs.tokenizer is van.tokenizer
    assert (rs.num_image_tokens, rs.max_new_tokens, rs.dtype) == (direct.num_image_tokens, 8, torch.float32)
    p = rs.prepare_tiles("f", _tiles(), speed=5.0, target_point=TP, target_point_next=TPN)
    q = direct.prepare_tiles("f", _tiles(), speed=5.0, target_point=TP, target_point_next=TPN)
    assert np.array_equal(rs.generate(p).action.q_p, direct.generate(q).action.q_p)
