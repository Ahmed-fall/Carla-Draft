"""Tests for shared DriveSPLIT components (updated command-aware vision-only plan)."""

from __future__ import annotations

import math

import pytest

from drivesplit.calibration.area_log_bias import (
    compute_area_log_bias,
    compute_visual_to_text_attention_ratio,
)
from drivesplit.calibration.command_audit import (
    compute_command_attention_mass,
    compute_commitment_gap,
    compute_csi,
    compute_d_feas,
    run_simlingo_checks_ac,
)
from drivesplit.causal.interventions import (
    apply_cmd_swap,
    check_injection_fidelity,
    compute_command_influence_share,
    compute_normalized_content_effect,
    compute_shortcut_ratio,
)
from drivesplit.config import load_config
from drivesplit.interfaces import NavigationCommand, validate_vision_output
from drivesplit.policy.ppo_lagrangian import LagrangianBudgetController
from drivesplit.policy.spatial_prior import build_vision_only_spatial_prior
from drivesplit.profiling.bootstrap import paired_bootstrap_ci
from drivesplit.profiling.cuda_profiler import StageLatencyProfiler, estimate_kv_cache_mb
from drivesplit.profiling.dataloader import build_offline_dataloader
from drivesplit.registry import build_vision_module, list_vision_modules


def test_config_loading_and_overrides() -> None:
    cfg = load_config(
        overrides=[
            "vision.method=drivesplit",
            "vision.rho=0.5",
            "carla.eval_mode=latency_injected",
        ]
    )
    assert cfg["vision"]["method"] == "drivesplit"
    assert cfg["vision"]["rho"] == pytest.approx(0.5)
    assert cfg["carla"]["eval_mode"] == "latency_injected"
    assert cfg["experiment"]["seeds"] == [42, 43, 44]
    assert cfg["carla"]["junction_suite"]["max_junctions"] == 20


def test_vision_only_spatial_prior_shifts_with_command() -> None:
    left_prior = build_vision_only_spatial_prior(12.0, int(NavigationCommand.LEFT), grid_hw=(16, 16))
    right_prior = build_vision_only_spatial_prior(12.0, int(NavigationCommand.RIGHT), grid_hw=(16, 16))

    # Left command should place more prior mass on left half of image; right command on right half
    left_half_L = sum(row[c] for row in left_prior for c in range(8))
    right_half_L = sum(row[c] for row in left_prior for c in range(8, 16))
    assert left_half_L > right_half_L

    left_half_R = sum(row[c] for row in right_prior for c in range(8))
    right_half_R = sum(row[c] for row in right_prior for c in range(8, 16))
    assert right_half_R > left_half_R


def test_lagrangian_dual_update() -> None:
    ctrl = LagrangianBudgetController()
    lam0 = ctrl.lam
    lam1, err1 = ctrl.update_dual(effective_rho=0.65, target_rho=0.50)
    assert err1 == pytest.approx(0.15)
    assert lam1 > lam0
    for _ in range(100):
        ctrl.update_dual(effective_rho=0.35, target_rho=0.85)
    assert ctrl.lam == 0.0


def test_member4_checks_ac_csi_dfeas_and_log_bias() -> None:
    res_ok = run_simlingo_checks_ac({"eval_route_as": "command", "user_flag": True, "hist_len": 1})
    assert res_ok.all_passed is True
    res_bad = run_simlingo_checks_ac({"eval_route_as": "target_point", "user_flag": True, "hist_len": 4})
    assert res_bad.all_passed is False

    # CSI: identical separation to oracle -> CSI == 1.0
    oracle_l = [(5.0, -2.0), (10.0, -6.0)]
    oracle_r = [(5.0, 2.0), (10.0, 6.0)]
    assert compute_csi(oracle_l, oracle_r, oracle_l, oracle_r) == pytest.approx(1.0)
    # Collapsed model ignores command -> CSI == 0.0
    assert compute_csi(oracle_l, oracle_l, oracle_l, oracle_r) == pytest.approx(0.0)

    d_feas_slow = compute_d_feas(5.0)
    d_feas_fast = compute_d_feas(15.0)
    assert d_feas_fast > d_feas_slow > 0.0
    assert compute_commitment_gap(28.0, 20.0) == pytest.approx(8.0)

    cmd_attn = compute_command_attention_mass([0.2, 0.3, 0.1, 0.4], visual_indices=[0, 1], command_indices=[2])
    assert cmd_attn["command_attn_mass"] == pytest.approx(0.1)
    assert cmd_attn["command_to_visual_ratio"] == pytest.approx(0.2)

    biases = compute_area_log_bias([1, 4, 16])
    assert biases[0] == pytest.approx(0.0)
    assert biases[1] == pytest.approx(math.log(4.0))
    assert biases[2] == pytest.approx(math.log(16.0))
    assert compute_visual_to_text_attention_ratio([0.3, 0.3, 0.2, 0.2], num_visual_tokens=2) == pytest.approx(1.5)


def test_member5_causal_injection_cmd_swap_cis_and_shortcut_ratio() -> None:
    traj = [(1.0, 0.0), (2.0, 0.1), (3.0, 0.2)]
    res_ok = check_injection_fidelity(traj, [(1.0, 0.0001), (2.0, 0.1001), (3.0, 0.2001)])
    assert res_ok.passed is True
    assert res_ok.ade_m < 1e-3

    res_fail = check_injection_fidelity(traj, [(1.0, 0.05), (2.0, 0.15), (3.0, 0.25)])
    assert res_fail.passed is False

    assert apply_cmd_swap(int(NavigationCommand.LEFT), int(NavigationCommand.RIGHT)) == int(
        NavigationCommand.RIGHT
    )
    assert compute_shortcut_ratio(d_eswap=0.4, d_camblank=0.8) == pytest.approx(0.5)
    assert compute_command_influence_share(d_cmd=1.0, d_camblank=0.8, d_eswap=0.2) == pytest.approx(0.5)
    assert compute_normalized_content_effect(d_op=0.6, d_paraphrase=0.1, d_camblank=1.0) == pytest.approx(0.5)


def test_profiler_and_bootstrap_ci() -> None:
    kv_512 = estimate_kv_cache_mb(512)
    kv_256 = estimate_kv_cache_mb(256)
    assert kv_256 == pytest.approx(kv_512 * 0.5)

    profiler = StageLatencyProfiler(use_cuda=False)
    with profiler.measure("vit"):
        _ = sum(range(1000))
    assert profiler.summarize()["vit_mean_ms"] >= 0.0

    ci = paired_bootstrap_ci(
        method_scores=[80, 82, 85, 79, 88, 84, 83, 86],
        baseline_scores=[70, 72, 74, 71, 75, 73, 72, 76],
        num_resamples=1000,
        seed=42,
    )
    assert ci.mean_diff > 8.0
    assert ci.ci_low > 0.0


def test_all_registered_vision_modules_and_synthetic_dataloader() -> None:
    torch = pytest.importorskip("torch")
    methods = list_vision_modules()
    expected = {"vanilla", "split", "split_route_only", "drivesplit", "apt", "lofi", "tome"}
    assert expected.issubset(set(methods))

    cfg = load_config(overrides=["profiling.batch_size=2", "vision.image_size=[224,224]"])
    loader = build_offline_dataloader(cfg, synthetic=True, num_synthetic=4)
    batch = next(iter(loader))
    assert "command" in batch and "distance_to_junction_m" in batch

    for method in methods:
        m_cfg = load_config(
            overrides=[f"vision.method={method}", "vision.embed_dim=32", "vision.base_num_tokens=128"]
        )
        mod = build_vision_module(m_cfg)
        rho = 1.0 if method == "vanilla" else 0.50
        out = mod(batch["images"], batch["ego_state"], batch["command"], rho=rho)
        validate_vision_output(out, expected_embed_dim=32, base_num_tokens=128)
