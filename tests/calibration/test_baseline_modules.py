"""The registered apt/lofi/tome vision modules select with the same reductions as the SimLingo adapters."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from drivesplit.calibration import baselines  # noqa: E402,F401  (registers the modules)
from drivesplit.calibration.reduction import apt_reduce, lofi_reduce, tome_reduce  # noqa: E402
from drivesplit.config import load_config  # noqa: E402
from drivesplit.interfaces import NavInput, validate_vision_output  # noqa: E402
from drivesplit.registry import build_vision_module  # noqa: E402

N, DIM, BINS, RANK = 128, 64, 16, 16


def _build(method: str):
    cfg = load_config(overrides=[f"vision.method={method}", f"vision.embed_dim={DIM}",
                                 f"vision.base_num_tokens={N}"])
    torch.manual_seed(0)
    return build_vision_module(cfg)


def _nav(images):
    """Content-only baselines ignore navigation, but contract v2 requires a NavInput."""
    return NavInput.build(torch.tensor([[10.0, 0.5]]).repeat(images.shape[0], 1))


def _inputs(bsz: int = 2, four_d: bool = False):
    torch.manual_seed(1)
    shape = (bsz, 3, 224, 448) if four_d else (bsz, 2, 3, 224, 224)
    return torch.randn(*shape)


def _dense(mod, images):
    return mod.dense_encoder(images, None, _nav(images), rho=1.0)[0].detach()


def _expected(method, dense, tiles, rho):
    out = []
    for b in range(dense.shape[0]):
        feats = dense[b].reshape(2, N // 2, DIM)
        if method == "lofi":
            out.append(lofi_reduce(feats, rho, RANK))
        elif method == "tome":
            out.append(tome_reduce(feats, rho))
        else:
            out.append(apt_reduce(feats, tiles[b], rho, BINS))
    return out


@pytest.mark.parametrize("method", ["apt", "lofi", "tome"])
def test_stub_uses_shared_reduction(method):
    mod = _build(method)
    images = _inputs()
    tokens, area_k, aux = mod(images, None, _nav(images), rho=0.5)
    validate_vision_output((tokens, area_k, aux), expected_embed_dim=DIM, base_num_tokens=N)
    exp = _expected(method, _dense(mod, images), images, 0.5)
    for b, red in enumerate(exp):
        assert torch.allclose(tokens[b], red.tokens, atol=1e-6)
        assert torch.equal(area_k[b], red.area_k)
    assert tokens.shape[1] == exp[0].tokens.shape[0]
    assert aux["effective_rho"] == pytest.approx(tokens.shape[1] / N)
    assert aux["method"] == method


def test_lofi_effective_rho_is_target():
    mod = _build("lofi")
    _, _, aux = mod(_inputs(), None, _nav(_inputs()), rho=0.5)
    assert aux["effective_rho"] == 0.5


def test_area_k_sums_to_dense_token_count():
    for method in ("apt", "tome"):
        _, area_k, _ = _build(method)(_inputs(), None, _nav(_inputs()), rho=0.5)
        assert (area_k.sum(dim=1) == N).all()


def test_apt_splits_4d_images_into_two_resized_halves():
    mod = _build("apt")
    images = _inputs(four_d=True)
    tokens, _, _ = mod(images, None, _nav(images), rho=0.5)
    halves = torch.stack([images[..., :224], images[..., 224:]], dim=1)  # [B, 2, 3, 224, 224]
    tiles = torch.nn.functional.interpolate(
        halves.flatten(0, 1), size=(448, 448), mode="bilinear", align_corners=False
    ).reshape(images.shape[0], 2, 3, 448, 448)
    exp = _expected("apt", _dense(mod, images), tiles, 0.5)
    for b, red in enumerate(exp):
        assert torch.allclose(tokens[b], red.tokens, atol=1e-6)


@pytest.mark.parametrize("method", ["apt", "lofi", "tome"])
def test_non_square_tile_grid_raises(method):
    cfg = load_config(overrides=[f"vision.method={method}", f"vision.embed_dim={DIM}",
                                 "vision.base_num_tokens=100"])  # 50 per tile: not an even square
    with pytest.raises(ValueError, match="even square"):
        build_vision_module(cfg)(_inputs(1), None, _nav(_inputs(1)), rho=0.5)
