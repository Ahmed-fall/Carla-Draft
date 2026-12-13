"""Tests for shared DriveSPLIT infrastructure (config, M2-M6 modules, and Integration Rule 1)."""

from __future__ import annotations

import math

import pytest

from drivesplit.calibration.area_log_bias import (
    compute_area_log_bias,
    compute_visual_to_text_attention_ratio,
)
from drivesplit.causal.interventions import (
    check_injection_fidelity,
    compute_normalized_content_effect,
    compute_shortcut_ratio,
)
from drivesplit.config import load_config
from drivesplit.interfaces import validate_vision_output
from drivesplit.policy.corridor_projector import project_stopping_corridor
from drivesplit.policy.ppo_lagrangian import LagrangianBudgetController
from drivesplit.profiling.bootstrap import paired_bootstrap_ci
from drivesplit.profiling.cuda_profiler import StageLatencyProfiler, estimate_kv_cache_mb
from drivesplit.registry import build_vision_module, list_vision_modules


def test_config_loading_and_overrides() -> None:
    cfg = load_config(overrides=["vision.method=drivesplit", "vision.rho=0.5", "carla.eval_mode=latency_injected"])
    assert cfg["vision"]["method"] == "drivesplit"
    assert cfg["vision"]["rho"] == pytest.approx(0.5)
    assert cfg["carla"]["eval_mode"] == "latency_injected"
    assert cfg["experiment"]["seeds"] == [42, 43, 44]


def test_corridor_projector_non_empty_and_bounded() -> None:
    mask = project_stopping_corridor(
        v_ego_mps=12.0,
        target_points_xy=[(15.0, 0.0), (30.0, 2.0)],
        grid_hw=(16, 16),
    )
    assert len(mask) == 16 and len(mask[0]) == 16
    flat = [v for row in mask for v in row]
    assert max(flat) > 0.0
    assert min(flat) >= 0.0
    assert max(flat) <= 1.0


def test_lagrangian_dual_update() -> None:
    ctrl = LagrangianBudgetController()
    lam0 = ctrl.lam
    # Exceeding budget increases lambda
    lam1, err1 = ctrl.update_dual(effective_rho=0.65, target_rho=0.50)
    assert err1 == pytest.approx(0.15)
    assert lam1 > lam0
    # Staying well below budget decreases lambda clamped at 0
    for _ in range(100):
        ctrl.update_dual(effective_rho=0.35, target_rho=0.85)
    assert ctrl.lam == 0.0


def test_patch_area_log_bias_math() -> None:
    biases = compute_area_log_bias([1, 4, 16])
    assert biases[0] == pytest.approx(0.0)
    assert biases[1] == pytest.approx(math.log(4.0))
    assert biases[2] == pytest.approx(math.log(16.0))

    ratio = compute_visual_to_text_attention_ratio([0.3, 0.3, 0.2, 0.2], num_visual_tokens=2)
    assert ratio == pytest.approx(0.6 / 0.4)


def test_causal_injection_check_and_shortcut_ratio() -> None:
    traj = [(1.0, 0.0), (2.0, 0.1), (3.0, 0.2)]
    res_ok = check_injection_fidelity(traj, [(1.0, 0.0001), (2.0, 0.1001), (3.0, 0.2001)])
    assert res_ok.passed is True
    assert res_ok.ade_m < 1e-3

    res_fail = check_injection_fidelity(traj, [(1.0, 0.05), (2.0, 0.15), (3.0, 0.25)])
    assert res_fail.passed is False

    sr = compute_shortcut_ratio(d_eswap=0.4, d_camblank=0.8)
    assert sr == pytest.approx(0.5)
    rho_op = compute_normalized_content_effect(d_op=0.6, d_paraphrase=0.1, d_camblank=1.0)
    assert rho_op == pytest.approx(0.5)


def test_profiler_and_bootstrap_ci() -> None:
    kv_512 = estimate_kv_cache_mb(512)
    kv_256 = estimate_kv_cache_mb(256)
    assert kv_256 == pytest.approx(kv_512 * 0.5)

    profiler = StageLatencyProfiler(use_cuda=False)
    with profiler.measure("vit"):
        _ = sum(range(1000))
    summary = profiler.summarize()
    assert summary["vit_mean_ms"] >= 0.0

    ci = paired_bootstrap_ci(
        method_scores=[80, 82, 85, 79, 88, 84, 83, 86],
        baseline_scores=[70, 72, 74, 71, 75, 73, 72, 76],
        num_resamples=1000,
        seed=42,
    )
    assert ci.mean_diff > 8.0
    assert ci.ci_low > 0.0
    assert ci.ci_high > ci.ci_low


def test_all_registered_vision_modules_comply_with_integration_rule_1() -> None:
    torch = pytest.importorskip("torch")
    methods = list_vision_modules()
    assert {"vanilla", "split", "drivesplit", "apt", "lofi", "tome"}.issubset(set(methods))

    images = torch.randn(2, 2, 3, 224, 224)
    ego_state = torch.tensor([[10.0, 0.0], [5.0, 0.0]])
    target_points = torch.tensor([[[15.0, 0.0]], [[12.0, -1.5]]])

    for method in methods:
        cfg = load_config(
            overrides=[f"vision.method={method}", "vision.embed_dim=32", "vision.base_num_tokens=128"]
        )
        mod = build_vision_module(cfg)
        rho = 1.0 if method == "vanilla" else 0.50
        out = mod(images, ego_state, target_points, rho=rho)
        validate_vision_output(out, expected_embed_dim=32, base_num_tokens=128)
