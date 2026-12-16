"""APT / LoFi / ToMe adapters on the tiny SimLingo (2 tiles x 4 tokens, one 2x2 block per tile)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("hydra")
pytest.importorskip("pytorch_lightning")

from drivesplit.calibration import adapters as A  # noqa: E402
from drivesplit.causal.adapters.simlingo_adapter import SimLingoAdapter  # noqa: E402
from drivesplit.causal.adapters.simlingo_paths import ensure_simlingo_importable  # noqa: E402

try:
    ensure_simlingo_importable()
except (FileNotFoundError, ImportError):
    pytest.skip("SimLingo not found: clone third_party/simlingo (see README)", allow_module_level=True)

from tests.causal import simlingo_fakes as F  # noqa: E402

TP, TPN = (10.0, 0.5), (20.0, -1.0)
CFG = {"calibration": {"baselines": {"apt_entropy_bins": 16, "lofi_svd_rank": 16}}}
NAMES = ["apt", "lofi", "tome"]
EXPECT_TOKENS = {"apt": 5, "lofi": 4, "tome": 4}


@pytest.fixture(scope="module")
def tiny():
    return F.build_tiny_simlingo(seed=0)


def _base(tiny):
    model, tok = tiny
    return SimLingoAdapter(model, tok, F.get_conv_template, device="cpu", dtype=torch.float32,
                           num_image_tokens=F.NUM_IMAGE_TOKENS, max_new_tokens=8)


def _tiles(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(F.N_TILES, 3, F.TILE_HW, F.TILE_HW, generator=g)


def _prep(ad, tiles=None):
    return ad.prepare_tiles("f", _tiles() if tiles is None else tiles, speed=5.0, target_point=TP,
                            target_point_next=TPN)


def test_rho_one_returns_vanilla_adapter(tiny):
    base = _base(tiny)
    for n in NAMES:
        assert A.build_m4_adapter(n, base, 1.0, CFG) is base


def test_unknown_name_rejected(tiny):
    with pytest.raises(ValueError):
        A.build_m4_adapter("nope", _base(tiny), 0.5, CFG)


@pytest.mark.parametrize("name", NAMES)
def test_generate_at_rho_half_runs_and_reports_tokens(tiny, name):
    ad = A.build_m4_adapter(name, _base(tiny), 0.5, CFG)
    assert ad.n_kept() == EXPECT_TOKENS[name] == ad.num_image_tokens
    p = _prep(ad)
    assert p.query.count("<IMG_CONTEXT>") == ad.n_kept()
    r = ad.generate(p)
    assert np.isfinite(r.action.q_p).all() and np.isfinite(r.action.q_w).all()
    assert r.n_tokens_llm == ad.n_kept()
    assert r.n_tokens_vit == F.N_TILES * 1024
    assert ad.realized_rho == pytest.approx(ad.n_kept() / 8)


@pytest.mark.parametrize("name", NAMES)
def test_injection_holds_under_reduction(tiny, name):
    ad = A.build_m4_adapter(name, _base(tiny), 0.5, CFG)
    p = _prep(ad)
    gen = ad.generate(p)
    tf = ad.teacher_force(p, token_ids=gen.token_ids)
    ade = np.linalg.norm(np.asarray(tf.action.q_p) - np.asarray(gen.action.q_p), axis=-1).mean()
    assert ade < 1e-6
    ade_w = np.linalg.norm(np.asarray(tf.action.q_w) - np.asarray(gen.action.q_w), axis=-1).mean()
    assert ade_w < 1e-6


def test_apt_merges_the_flat_tile(tiny):
    ad = A.build_m4_adapter("apt", _base(tiny), 0.5, CFG)
    tiles = _tiles()
    tiles[1] = (0.5 - torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    ad.generate(_prep(ad, tiles))
    assert ad.last_reduction.keep_mask.tolist() == [False, True]


@pytest.mark.parametrize("name", ["apt", "tome"])  # LoFi drops tokens: area_k is all ones (sum = n_kept)
def test_last_reduction_area_k_sum(tiny, name):
    ad = A.build_m4_adapter(name, _base(tiny), 0.5, CFG)
    assert ad.last_reduction is None
    ad.generate(_prep(ad))
    assert int(ad.last_reduction.area_k.sum()) == 8


@pytest.mark.parametrize("name,bad", [("apt", {}), ("lofi", {}),
                                      ("apt", {"calibration": {"baselines": {"lofi_svd_rank": 4}}}),
                                      ("lofi", {"calibration": {"baselines": {"apt_entropy_bins": 4}}})])
def test_missing_hyperparameter_raises(tiny, name, bad):
    with pytest.raises(ValueError):
        A.build_m4_adapter(name, _base(tiny), 0.5, bad)
    with pytest.raises(ValueError):
        A._ADAPTERS[name].from_adapter(_base(tiny), rho=0.5)  # cfg=None


def test_tome_needs_no_cfg(tiny):
    assert A._ADAPTERS["tome"].from_adapter(_base(tiny), rho=0.5).n_kept() == 4


def test_cfg_values_reach_reduce(tiny, monkeypatch):
    seen = {}
    real_apt, real_lofi = A.apt_reduce, A.lofi_reduce
    monkeypatch.setattr(A, "apt_reduce", lambda f, t, rho, bins: seen.update(bins=bins) or real_apt(f, t, rho, bins))
    monkeypatch.setattr(A, "lofi_reduce", lambda f, rho, rank: seen.update(rank=rank) or real_lofi(f, rho, rank))
    cfg = {"calibration": {"baselines": {"apt_entropy_bins": 8, "lofi_svd_rank": 1}}}
    for n in ("apt", "lofi"):
        ad = A.build_m4_adapter(n, _base(tiny), 0.5, cfg)
        ad.generate(_prep(ad))
    assert seen == {"bins": 8, "rank": 1}
