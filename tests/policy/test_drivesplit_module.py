"""Registered ``drivesplit`` vision module: Integration Rule 1 with a working budget."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from drivesplit.config import load_config  # noqa: E402
from drivesplit.interfaces import NavInput, validate_vision_output  # noqa: E402
from drivesplit.policy.drivesplit_model import DriveSPLITVision  # noqa: E402
from drivesplit.policy.geometry import kept_for_budget  # noqa: E402
from drivesplit.registry import build_vision_module  # noqa: E402


def _module(*extra):
    cfg = load_config(overrides=["vision.method=drivesplit", "vision.embed_dim=32", "vision.base_num_tokens=128", *extra])
    torch.manual_seed(0)
    return build_vision_module(cfg)


IMAGES = torch.randn(2, 2, 3, 224, 224)
EGO = torch.tensor([[10.0, 0.0], [3.0, 0.0]])
TPS = torch.tensor([[[15.0, -4.0]], [[12.0, 2.0]]])


def nav(command=(1, 4), tps=TPS, route_as="command"):
    return NavInput.build(tps[: len(command)], torch.tensor(command), route_as=route_as)


def test_registered_module_follows_rho_in_exact_mode():
    mod = _module("policy.decision_mode=exact")
    assert isinstance(mod, DriveSPLITVision) and mod.policy.head.base is mod.decision_head
    for rho in (0.35, 0.5, 0.7, 0.85):
        out = mod(IMAGES, EGO, nav(), rho=rho)
        validate_vision_output(out, expected_embed_dim=32, base_num_tokens=128)
        tokens, area_k, aux = out
        k = kept_for_budget(rho, 32, 128)
        assert tokens.shape == (2, 32 + 3 * k, 32)
        assert abs(aux["effective_rho"] - rho) <= 1.5 * 3 / 128
        assert set(area_k.unique().tolist()) <= {4, 16}


def test_expected_mode_dynamic_lengths_are_packed():
    mod = _module()
    tokens, area_k, aux = mod(IMAGES, EGO, nav(tps=torch.tensor([[[15.0, 0.0]], [[12.0, -1.5]]])), rho=0.5)
    validate_vision_output((tokens, area_k, aux), expected_embed_dim=32, base_num_tokens=128)
    assert abs(aux["effective_rho"] - 0.5) < 0.1
    assert aux["keep_mask"].shape == (2, 32) and aux["corridor_mask"].shape == (2, 4, 8)
    assert aux["m5_split_mask"].shape == (2, 32)
    if "cu_seqlens" in aux:
        assert tokens.ndim == 2 and int(aux["cu_seqlens"][-1]) == tokens.shape[0]


def test_navigation_inputs_and_prior_modes():
    mod = _module()
    with pytest.raises(TypeError, match="ambiguous"):  # contract v2: no dtype guessing
        mod(IMAGES, EGO, torch.tensor([1, 6]), rho=0.5)
    with pytest.raises(TypeError, match="NavInput"):
        mod(IMAGES, EGO, None, rho=0.5)
    with pytest.raises(ValueError, match="batch"):
        mod(IMAGES, EGO, nav(command=(1,)), rho=0.5)
    for mode in ("command", "route", "none"):
        mod = _module(f"policy.prior_mode={mode}")
        _, _, aux = mod(IMAGES, EGO, nav(command=(1, 2)), rho=0.5)
        if mode == "none":
            assert float(aux["corridor_mask"].abs().sum()) == 0.0
        else:
            assert float(aux["corridor_mask"].max()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        _module("policy.prior_mode=map")


def test_command_changes_prior_and_log_bias_flag():
    mod = _module("vision.use_area_log_bias=true")
    _, area_k, a1 = mod(IMAGES[:1], EGO[:1], nav(command=(1,)), rho=0.5)
    _, _, a2 = mod(IMAGES[:1], EGO[:1], nav(command=(2,)), rho=0.5)
    assert not torch.equal(a1["corridor_mask"], a2["corridor_mask"])
    assert torch.allclose(a1["area_log_bias"], torch.log(area_k.float()))
    assert np.asarray(a1["m5_split_mask"]).dtype == bool
