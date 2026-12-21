"""FU-4 (canonical APT, shared budget rounding, coarse28_mean) and FU-3's M3 side (previt_backend)."""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from drivesplit.budget import merge_count
from drivesplit.calibration.reduction import apt_reduce, block_entropy
from drivesplit.policy import baselines as B
from drivesplit.policy.budget_policy import BudgetPolicy, tiles_to_canvas
from drivesplit.policy.checkpoint import (
    Coarse28MeanRegionEncoder,
    build_region_encoder,
    load_checkpoint,
    save_checkpoint,
)
from drivesplit.policy.command_prior import build_route_prior
from drivesplit.policy.geometry import (
    SIMLINGO_GRID,
    RegionGrid,
    canvas_to_tile_major,
    kept_for_budget,
    tile_major_to_canvas,
)
from drivesplit.vision import previt_backend as PB

LATTICE = {0.85: 434, 0.70: 359, 0.50: 257, 0.35: 179}


# ----------------------------------------------------------------------------- fakes
class FakeInternViTEmbeddings(nn.Module):
    """InternVisionEmbeddings' interface: 14 px conv, 32x32 (+CLS) positions, bicubic ``_get_pos_embed``."""

    def __init__(self, dim=8, image_size=448, patch=14, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.image_size, self.patch_size = image_size, patch
        self.patch_embedding = nn.Conv2d(3, dim, patch, patch)
        g = image_size // patch
        self.position_embedding = nn.Parameter(torch.randn(1, 1 + g * g, dim))

    def _get_pos_embed(self, pos_embed, H, W):  # InternViT's implementation
        g = self.image_size // self.patch_size
        pe = pos_embed.float().reshape(1, g, g, -1).permute(0, 3, 1, 2)
        pe = F.interpolate(pe, size=(H, W), mode="bicubic", align_corners=False)
        return pe.reshape(1, -1, H * W).permute(0, 2, 1).to(pos_embed.dtype)


class FakeVisionModel(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.embeddings = FakeInternViTEmbeddings(dim)


class FakeSimLingo:
    """``model.vision_model.image_encoder.model.vision_model`` path of SimLingo's DrivingModel."""

    def __init__(self, dim=8):
        vm = FakeVisionModel(dim)
        internvl = type("InternVL", (), {"vision_model": vm})()
        enc = type("Enc", (), {"model": internvl})()
        self.vision_model = type("VM", (), {"image_encoder": enc})()


def _tiles(seed=0, n=2, hw=448):
    return torch.randn(n, 3, hw, hw, generator=torch.Generator().manual_seed(seed))


# ----------------------------------------------------------------------------- D5c
def test_kept_for_budget_is_merge_count_on_the_lattice():
    for rho, n_llm in LATTICE.items():
        m = merge_count(512, 128, rho)
        assert kept_for_budget(rho, 128, 512) == 128 - m
        assert 512 - 3 * m == n_llm
    assert kept_for_budget(1.0, 128, 512) == 128


# ----------------------------------------------------------------------------- D5b
def test_entropy_selector_is_m4_apt_exactly():
    tiles = _tiles(3)
    tiles[0, :, :56, :56] = 0.0  # a flat block: lowest entropy, merged first
    feats = torch.randn(2, 256, 4)
    ent = B.tile_major_entropy(tiles, 16)
    np.testing.assert_array_equal(ent, block_entropy(tiles, 16, 16))
    for rho in LATTICE:
        m4_merged = apt_reduce(feats, tiles, rho, 16).merge_mask
        keep = B.select("entropy", rho, SIMLINGO_GRID, 512, entropy=ent)
        np.testing.assert_array_equal(canvas_to_tile_major(~keep, SIMLINGO_GRID), m4_merged)
        assert int((~keep).sum()) == merge_count(512, 128, rho)
    assert not B.select("entropy", 0.85, SIMLINGO_GRID, 512, entropy=ent)[0]


def test_entropy_ties_follow_apt_lower_tile_major_index():
    ent = np.zeros(128)
    keep = B.apt_keep(ent, 0.85, SIMLINGO_GRID, 512)
    merged = canvas_to_tile_major(~keep, SIMLINGO_GRID)
    assert merged[: merge_count(512, 128, 0.85)].all() and not merged[merge_count(512, 128, 0.85):].any()
    with pytest.raises(ValueError):
        B.apt_keep(np.zeros(64), 0.5, SIMLINGO_GRID, 512)


def test_canvas_to_tiles_inverts_tiles_to_canvas():
    tiles = _tiles(1, hw=16)
    canvas = tiles_to_canvas(tiles[None])[0]
    torch.testing.assert_close(B.canvas_to_tiles(canvas, 2), tiles)


def test_old_m3_entropy_copy_is_gone():
    assert not hasattr(B, "region_entropy") and not hasattr(B, "grey_from_rgb_uint8")


def test_synthetic_task_entropy_is_tile_major_block_entropy():
    from drivesplit.policy.rewards import SyntheticHazardTask
    from drivesplit.policy.synthetic import frame_to_canvas_tensor, generate_frame

    task = SyntheticHazardTask(2, seed=3)
    canvas = frame_to_canvas_tensor(generate_frame(1, 3).image)[0]
    np.testing.assert_allclose(task.entropy[1], block_entropy(B.canvas_to_tiles(canvas, 2), 16, 16))


# ----------------------------------------------------------------------------- coarse28_mean
def test_coarse28_mean_matches_d1_e_c_definition():
    sim = FakeSimLingo(dim=8)
    enc = build_region_encoder("coarse28_mean", simlingo_model=sim)
    assert isinstance(enc, Coarse28MeanRegionEncoder) and enc.out_dim == 8
    tiles = _tiles(5)
    tok, hw = enc(tiles_to_canvas(tiles[None]))
    assert hw == (8, 16) and tok.shape == (1, 128, 8)

    emb = sim.vision_model.image_encoder.model.vision_model.embeddings
    with torch.no_grad():  # DECISIONS.md D1 section 2.4, verbatim
        pos_f = emb._get_pos_embed(emb.position_embedding[:, 1:], 32, 32)
        pos_c = F.avg_pool2d(pos_f.transpose(1, 2).reshape(1, 8, 32, 32), 2).flatten(2).transpose(1, 2)
        e_c = emb.patch_embedding(F.avg_pool2d(tiles, 2)).flatten(2).transpose(1, 2) + pos_c  # [2, 256, 8]
    grid = e_c.reshape(2, 16, 16, 8)
    for t in (0, 1):
        for r in (0, 3, 7):
            for c in (0, 5, 7):
                want = grid[t, 2 * r:2 * r + 2, 2 * c:2 * c + 2].reshape(4, 8).mean(0)
                torch.testing.assert_close(tok[0, r * 16 + t * 8 + c], want, rtol=1e-5, atol=1e-5)
    assert not any(p.requires_grad for p in enc.parameters())


def test_coarse28_mean_weights_are_not_saved(tmp_path):
    sim = FakeSimLingo(dim=8)
    arch = {"encoder": "coarse28_mean", "head_dim": 16, "num_heads": 2, "num_layers": 1, "budget_offset": True,
            "n_freq": 2, "base_num_tokens": 512, "region_px": 56, "entropy_bins": 16}
    enc = build_region_encoder("coarse28_mean", simlingo_model=sim)
    policy = BudgetPolicy(in_dim=8, base_num_tokens=512, head_dim=16, num_heads=2, num_layers=1, encoder=enc, n_freq=2)
    path = save_checkpoint(tmp_path / "p.pt", policy, arch)
    assert not any(k.startswith("encoder.") for k in torch.load(path)["policy_state"])
    loaded, _ = load_checkpoint(path, simlingo_model=sim)
    assert isinstance(loaded.encoder, Coarse28MeanRegionEncoder)
    with pytest.raises(ValueError, match="coarse28_mean"):
        build_region_encoder("m2_internvit", simlingo_model=sim)


# ----------------------------------------------------------------------------- previt_backend.select_mask
def _backend(seed=0, **kw):
    sim = FakeSimLingo(dim=8)
    torch.manual_seed(seed)
    enc = build_region_encoder("coarse28_mean", simlingo_model=sim)
    policy = BudgetPolicy(in_dim=8, base_num_tokens=512, head_dim=16, num_heads=2, num_layers=1, encoder=enc, n_freq=2)
    return PB.PrevitBackend(PB.find_internvl(sim), policy=policy, **kw)


TP = [[12.0, 0.4], [30.0, -6.0]]


@pytest.mark.parametrize("command", [None, 1, 2, 3, 4, 5, 6])
def test_select_mask_contract(command):
    be = _backend()
    tiles = _tiles(2)
    for rho in (1.0, *LATTICE):
        mask = be.select_mask(tiles, speed=6.3, target_points=torch.tensor(TP), command=command, rho=rho,
                              frame_id="f", seed=42, salt=0)
        assert isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.shape == (128,)
        assert int(mask.sum()) == merge_count(512, 128, rho)
        again = be.select_mask(tiles, speed=6.3, target_points=TP, command=command, rho=rho,
                               frame_id="other", seed=7, salt=3)
        np.testing.assert_array_equal(mask, again)  # deterministic; ids/seeds do not change it


def test_select_mask_is_the_policy_exact_decision_in_tile_major_order():
    be = _backend(seed=1)
    tiles = _tiles(4)
    canvas = tiles_to_canvas(tiles[None])
    out = be.policy(be.policy.encoder(canvas)[0], rho=0.5, v_ego_mps=4.0, command=0,
                    prior=torch.as_tensor(build_route_prior(4.0, TP, grid=SIMLINGO_GRID))[None], grid_hw=(8, 16))
    keep = be.policy.decide(out, 0.5, mode="exact")[0].numpy()
    mask = be.select_mask(tiles, speed=4.0, target_points=TP, command=None, rho=0.5, frame_id="f", seed=0, salt=0)
    np.testing.assert_array_equal(mask, canvas_to_tile_major(~keep, SIMLINGO_GRID))
    np.testing.assert_array_equal(tile_major_to_canvas(mask, SIMLINGO_GRID), ~keep)


def test_conditioning_route_only_vs_command(monkeypatch):
    """command=None -> command id 0 + route prior; else the command prior at SimLingo's int(|tp|) distance."""
    from drivesplit.policy.command_prior import build_command_prior

    be = _backend(seed=2)
    seen = []
    forward = be.policy.forward

    def spy(tokens, **kw):
        seen.append(kw)
        return forward(tokens, **kw)

    monkeypatch.setattr(be.policy, "forward", spy)
    be.policy.__call__ = spy
    monkeypatch.setattr(type(be.policy), "__call__", lambda self, *a, **k: spy(*a, **k))
    for c in (None, 2):
        be.select_mask(_tiles(6), speed=8.04, target_points=TP, command=c, rho=0.35, frame_id="f", seed=0, salt=0)
    route, cmd = seen
    assert route["command"] == 0 and cmd["command"] == 2 and route["v_ego_mps"] == cmd["v_ego_mps"] == 8.04
    np.testing.assert_allclose(route["prior"][0].numpy(), build_route_prior(8.04, TP, grid=SIMLINGO_GRID))
    np.testing.assert_allclose(cmd["prior"][0].numpy(), build_command_prior(8.04, 2, 12, grid=SIMLINGO_GRID))


def test_select_mask_rejects_bad_input():
    be = _backend()
    with pytest.raises(ValueError):
        be.select_mask(_tiles(0, n=1), speed=1.0, target_points=TP, command=1, rho=0.5, frame_id="f", seed=0, salt=0)
    with pytest.raises(ValueError):
        be.select_mask(_tiles(0), speed=1.0, target_points=TP, command=1, rho=0.0, frame_id="f", seed=0, salt=0)
    with pytest.raises(RuntimeError):
        PB.PrevitBackend(None).select_mask(_tiles(0), speed=1.0, target_points=TP, command=1, rho=0.5,
                                           frame_id="f", seed=0, salt=0)


# ----------------------------------------------------------------------------- previt_backend.encode
def test_encode_points_to_m2_until_encode_previt_lands(monkeypatch):
    monkeypatch.setattr(PB, "m2_encode_previt", lambda: None)
    with pytest.raises(NotImplementedError, match="encode_previt"):
        _backend().encode(_tiles(0), np.zeros(128, dtype=bool))


def test_encode_calls_encode_previt_with_internvl():
    seen = {}

    def fake_encode_previt(internvl, tiles, merged_mask):
        seen.update(internvl=internvl, n=int(np.asarray(merged_mask).sum()))
        return "encoding"

    be = _backend(encode_fn=fake_encode_previt)
    mask = np.zeros(128, dtype=bool)
    mask[:5] = True
    assert be.encode(_tiles(0), mask) == "encoding"
    assert seen["internvl"] is be.internvl and seen["n"] == 5


def test_describe_mask_counts():
    m = np.zeros(128, dtype=bool)
    m[: merge_count(512, 128, 0.5)] = True
    assert PB.describe_mask(m) == {"merged_blocks": 85, "n_tokens_llm": 257, "rho_realized": 257 / 512}


def test_tiny_grid_backend_runs_through_m4_drivesplit_adapter(monkeypatch, tmp_path):
    """End to end on M5's tiny SimLingo: M4's adapter calls our select_mask and accepts its masks."""
    from drivesplit.calibration.adapters import SplitEncoding, build_m4_adapter
    from drivesplit.calibration.reduction import merge_blocks
    from drivesplit.causal.adapters import simlingo_adapter
    from drivesplit.config import load_config
    from tests.calibration.test_adapters import F as FK
    from tests.calibration.test_adapters import _tiles as tiny_tiles
    from tests.calibration.test_offline_audit import _prepare, base_adapter, record

    class TinyEncoder(nn.Module):  # 8 px tiles, one 2x2-token block per tile
        out_dim = 3

        def forward(self, canvas):
            y = F.avg_pool2d(canvas, FK.TILE_HW)
            return y.flatten(2).transpose(1, 2), (int(y.shape[-2]), int(y.shape[-1]))

    base = base_adapter(FK.build_tiny_simlingo(seed=0))
    internvl = base.model.vision_model.image_encoder.model
    policy = BudgetPolicy(in_dim=3, base_num_tokens=8, head_dim=16, num_heads=2, num_layers=1,
                          encoder=TinyEncoder(), n_freq=2)

    def encode(model, tiles, merged_mask):
        red = merge_blocks(model.extract_feature(tiles), merged_mask)
        return SplitEncoding(red.tokens, red.area_k, 4 * len(red.tokens))

    be = PB.PrevitBackend(internvl, policy=policy, full_tokens=8, n_tiles=2, encode_fn=encode)
    monkeypatch.setattr(simlingo_adapter, "tile_image", lambda rgb: tiny_tiles())
    for name in ("drivesplit", "split_route_only"):
        ad = build_m4_adapter(name, base, 0.5, load_config(), split_backend=be)
        out = ad.generate(_prepare(ad, record(0)))
        assert int(np.asarray(out.split_mask).sum()) == merge_count(8, 2, 0.5)
    grid = RegionGrid(rows=1, cols=2, n_tiles=2)
    assert grid.n_regions == be.n_blocks


def test_m4_load_split_backend_builds_ours_from_config(tmp_path):
    """The exact config.yaml wiring of #11: M4's load_split_backend -> build_backend -> select_mask."""
    from drivesplit.calibration.adapters import load_split_backend
    from drivesplit.config import load_config

    sim = FakeSimLingo(dim=8)
    arch = {"encoder": "coarse28_mean", "head_dim": 16, "num_heads": 2, "num_layers": 1, "budget_offset": True,
            "n_freq": 2, "base_num_tokens": 512, "region_px": 56, "entropy_bins": 16}
    enc = build_region_encoder("coarse28_mean", simlingo_model=sim)
    policy = BudgetPolicy(in_dim=8, base_num_tokens=512, head_dim=16, num_heads=2, num_layers=1, encoder=enc, n_freq=2)
    ckpt = save_checkpoint(tmp_path / "policy.pt", policy, arch)
    cfg = load_config()
    cfg["vision"]["checkpoint_path"] = str(ckpt)
    cfg["calibration"]["final"]["split_backend_factory"] = "drivesplit.vision.previt_backend:build_backend"
    base = type("Base", (), {"model": sim, "device": "cpu", "num_image_tokens": 512, "n_tiles": 2})()
    be = load_split_backend(base, cfg)
    assert isinstance(be, PB.PrevitBackend) and be.internvl is PB.find_internvl(sim)
    mask = be.select_mask(_tiles(9), speed=3.0, target_points=TP, command=4, rho=0.7, frame_id="f", seed=42, salt=0)
    assert mask.shape == (128,) and int(mask.sum()) == merge_count(512, 128, 0.7)
