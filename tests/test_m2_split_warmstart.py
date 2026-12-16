import math

import pytest

torch = pytest.importorskip("torch")

from drivesplit.vision.decision_head_split import SplitDecisionHeadSPLIT  # noqa: E402
from drivesplit.vision.split_warmstart import (  # noqa: E402
    TauControllerConfig,
    WARMSTART_TASK,
    atomic_save_checkpoint,
    build_checkpoint_payload,
    build_synthetic_split_batch,
    generate_split_targets,
    load_checkpoint_into,
    load_checkpoint_payload,
    maybe_update_tau_after_step,
    run_warmstart_step,
)


def _make_head(embed_dim: int = 16) -> SplitDecisionHeadSPLIT:
    return SplitDecisionHeadSPLIT(embed_dim=embed_dim, num_heads=4, mlp_hidden_dim=16)


def test_synthetic_batch_shapes_and_deterministic_for_fixed_seed():
    b1 = build_synthetic_split_batch(batch_size=2, num_parents=5, embed_dim=16, seed=123)
    b2 = build_synthetic_split_batch(batch_size=2, num_parents=5, embed_dim=16, seed=123)
    b3 = build_synthetic_split_batch(batch_size=2, num_parents=5, embed_dim=16, seed=124)

    p1, c1 = b1["parent_embeds"], b1["child_embeds"]
    p2, c2 = b2["parent_embeds"], b2["child_embeds"]
    p3, c3 = b3["parent_embeds"], b3["child_embeds"]

    assert p1.shape == (2, 5, 16)
    assert c1.shape == (2, 5, 4, 16)
    assert torch.equal(p1, p2)
    assert torch.equal(c1, c2)
    assert not torch.equal(p1, p3)
    assert b1["metadata"]["synthetic"] is True


def test_target_generation_four_children_bool_float_and_strict_threshold():
    parent = torch.zeros(1, 2, 8)
    # Child norms/values chosen so cosine dissimilarities are deterministic.
    child = torch.zeros(1, 2, 4, 8)
    # parent 0: max dissimilarity will be 0.0 when child equals parent direction? use explicit vectors
    parent = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]])
    child = torch.tensor([
        [
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],  # max=0.0
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],  # has 0.5
        ]
    ])
    # tau=0.0: equality (0.0 > 0.0) is False, 0.5>0.0 True
    out = generate_split_targets(parent_embeds=parent, child_embeds=child, tau_split=0.0)
    assert out["dissimilarity"].shape == (1, 2, 4)
    assert out["labels_bool"].dtype == torch.bool
    assert out["labels_float"].dtype == parent.dtype
    assert out["labels_bool"][0, 0].item() is False
    assert out["labels_bool"][0, 1].item() is True
    assert torch.equal(out["labels_float"], out["labels_bool"].to(dtype=parent.dtype))

    # strict equality at nonzero tau: max 0.5 is not > 0.5
    out_eq = generate_split_targets(parent_embeds=parent, child_embeds=child, tau_split=0.5)
    assert out_eq["labels_bool"][0, 1].item() is False


def test_training_step_head_output_finite_bce_and_metrics():
    torch.manual_seed(0)
    head = _make_head(embed_dim=16)
    batch = build_synthetic_split_batch(batch_size=2, num_parents=4, embed_dim=16, seed=7)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)

    result = run_warmstart_step(
        model=head,
        optimizer=opt,
        parent_embeds=batch["parent_embeds"],
        child_embeds=batch["child_embeds"],
        tau_split=0.3,
        train=True,
    )

    probs = result["probs"]
    targets = result["targets"]
    loss = result["loss"]
    metrics = result["metrics"]

    assert probs.shape == (2, 4)
    assert targets.shape == (2, 4)
    assert torch.isfinite(loss).all()
    assert loss.ndim == 0
    assert 0.0 <= metrics["mean_split_probability"] <= 1.0
    assert 0.0 <= metrics["target_split_fraction"] <= 1.0
    assert math.isclose(metrics["tau_used"], 0.3)
    assert "loss" in metrics and math.isfinite(metrics["loss"])


def test_gradient_flow_into_head_params_and_not_into_targets():
    torch.manual_seed(0)
    head = _make_head(embed_dim=16)
    batch = build_synthetic_split_batch(batch_size=2, num_parents=3, embed_dim=16, seed=11)
    parent = batch["parent_embeds"].clone().requires_grad_(True)
    child = batch["child_embeds"].clone().requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)

    result = run_warmstart_step(
        model=head,
        optimizer=opt,
        parent_embeds=parent,
        child_embeds=child,
        tau_split=0.4,
        train=True,
    )

    # Head params received gradients.
    grads = [p.grad for p in head.parameters() if p.requires_grad]
    assert grads
    assert all(g is not None for g in grads)
    assert any(float(g.abs().sum().item()) > 0.0 for g in grads)

    # Targets/labels are detached outputs (no grad path through target generation).
    assert result["targets"].requires_grad is False
    assert result["labels_bool"].requires_grad is False
    assert result["dissimilarity"].requires_grad is False


def test_tau_update_direction_and_current_targets_unchanged_after_update():
    tau0 = 0.5
    batch = build_synthetic_split_batch(batch_size=1, num_parents=4, embed_dim=8, seed=5)
    targets_before = generate_split_targets(
        parent_embeds=batch["parent_embeds"],
        child_embeds=batch["child_embeds"],
        tau_split=tau0,
    )["labels_bool"].clone()

    cfg = TauControllerConfig(target_rho=0.5, eta_tau=1e-2, bounds=(0.0, 1.0), bounds_policy="clip", update_every_step=1)

    over = maybe_update_tau_after_step(tau_current=tau0, step_index=0, measured_fraction=0.8, cfg=cfg)
    under = maybe_update_tau_after_step(tau_current=tau0, step_index=0, measured_fraction=0.2, cfg=cfg)

    assert over["updated"] is True
    assert under["updated"] is True
    assert over["tau_after"] > tau0
    assert under["tau_after"] < tau0

    # Current targets (computed from tau0) remain unchanged after tau state update.
    assert torch.equal(
        targets_before,
        generate_split_targets(
            parent_embeds=batch["parent_embeds"],
            child_embeds=batch["child_embeds"],
            tau_split=tau0,
        )["labels_bool"],
    )


def test_checkpoint_save_load_round_trip_and_resume_state(tmp_path):
    torch.manual_seed(0)
    head = _make_head(embed_dim=16)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    batch = build_synthetic_split_batch(batch_size=2, num_parents=3, embed_dim=16, seed=99)
    cfg = TauControllerConfig(target_rho=0.4, eta_tau=1e-3, bounds=(0.0, 1.0), bounds_policy="clip", update_every_step=1)

    # Run one step to populate optimizer state.
    run_warmstart_step(
        model=head,
        optimizer=opt,
        parent_embeds=batch["parent_embeds"],
        child_embeds=batch["child_embeds"],
        tau_split=0.5,
        train=True,
    )

    payload = build_checkpoint_payload(
        model=head,
        optimizer=opt,
        epoch=3,
        global_step=12,
        tau_current=0.42,
        tau_controller=cfg,
        seed=99,
        model_config={"embed_dim": 16, "num_heads": 4, "mlp_hidden_dim": 16, "dropout": 0.0, "use_driving_context": False, "context_dim": 0},
        extra={"note": "synthetic-test"},
    )
    ckpt_path = tmp_path / "warmstart_ckpt.pt"
    atomic_save_checkpoint(payload, ckpt_path)

    loaded = load_checkpoint_payload(ckpt_path, map_location="cpu")
    assert loaded["task"] == WARMSTART_TASK
    assert loaded["synthetic_only"] is True

    head2 = _make_head(embed_dim=16)
    opt2 = torch.optim.AdamW(head2.parameters(), lr=1e-3)
    restored = load_checkpoint_into(payload=loaded, model=head2, optimizer=opt2, strict=True)

    assert restored["epoch"] == 3
    assert restored["global_step"] == 12
    assert math.isclose(restored["tau_current"], 0.42)
    assert restored["seed"] == 99
    assert restored["tau_controller"]["target_rho"] == 0.4

    for p1, p2 in zip(head.parameters(), head2.parameters()):
        assert torch.equal(p1, p2)

    # Optimizer state keys restored (shape/content presence).
    assert opt2.state_dict().keys() == opt.state_dict().keys()


def test_invalid_checkpoint_format_task_rejected(tmp_path):
    bad = {"format_version": 999, "task": "wrong", "synthetic_only": True, "model_state": {}, "optimizer_state": {}, "model_config": {}, "tau_controller": {}, "epoch": 0, "global_step": 0, "tau_current": 0.5, "seed": 0}
    path = tmp_path / "bad.pt"
    torch.save(bad, path)
    with pytest.raises(ValueError, match="format_version"):
        load_checkpoint_payload(path, map_location="cpu")

    bad2 = dict(bad)
    bad2["format_version"] = 1
    torch.save(bad2, path)
    with pytest.raises(ValueError, match="task"):
        load_checkpoint_payload(path, map_location="cpu")


def test_invalid_dimensions_and_nonfinite_inputs_rejected():
    # Bad synthetic dims
    with pytest.raises((ValueError, TypeError)):
        build_synthetic_split_batch(batch_size=0, num_parents=2, embed_dim=8, seed=0)
    with pytest.raises((ValueError, TypeError)):
        build_synthetic_split_batch(batch_size=2, num_parents=2, embed_dim=-1, seed=0)

    head = _make_head(embed_dim=8)
    parent = torch.randn(1, 2, 8)
    bad_child = torch.randn(1, 2, 3, 8)  # wrong C
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    with pytest.raises(ValueError):
        run_warmstart_step(model=head, optimizer=opt, parent_embeds=parent, child_embeds=bad_child, tau_split=0.5, train=False)

    # Non-finite input
    bad_parent = torch.randn(1, 2, 8)
    bad_parent[0, 0, 0] = float("nan")
    child = torch.randn(1, 2, 4, 8)
    with pytest.raises(ValueError, match="finite"):
        run_warmstart_step(model=head, optimizer=opt, parent_embeds=bad_parent, child_embeds=child, tau_split=0.5, train=False)


def _load_mock_script_module():
    import importlib.util
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "train_m2_split_warmstart_mock.py"
    name = "train_m2_split_warmstart_mock_testmod"
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # dataclasses (and other stdlib) expect the module to be present in sys.modules
    # while the module body is executing.
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod


def _base_script_args(tmp_path):
    return [
        "--epochs", "1",
        "--steps-per-epoch", "1",
        "--batch-size", "1",
        "--num-parents", "2",
        "--embed-dim", "8",
        "--num-heads", "2",
        "--mlp-hidden-dim", "8",
        "--seed", "7",
        "--device", "cpu",
        "--dtype", "float32",
        "--checkpoint-path", str(tmp_path / "ckpt.pt"),
    ]


def test_mock_script_default_attn_proj_dim_preserves_legacy_behavior(tmp_path):
    mod = _load_mock_script_module()
    parser = mod.build_arg_parser()
    args = parser.parse_args(_base_script_args(tmp_path))

    assert args.attn_proj_dim is None
    cfg = mod._model_config(args)
    assert cfg["attn_proj_dim"] == cfg["embed_dim"] == 8

    model = SplitDecisionHeadSPLIT(**cfg)
    assert model.attn_proj_dim == 8
    assert model.q_proj.in_features == 8 and model.q_proj.out_features == 8


def test_mock_script_explicit_attn_proj_dim_reaches_head_and_checkpoint(tmp_path):
    mod = _load_mock_script_module()
    ckpt = tmp_path / "explicit.pt"
    argv = _base_script_args(tmp_path) + ["--attn-proj-dim", "4", "--checkpoint-path", str(ckpt)]
    args = mod.build_arg_parser().parse_args(argv)

    cfg = mod._model_config(args)
    assert cfg["attn_proj_dim"] == 4
    assert cfg["embed_dim"] == 8

    rc = mod.main(argv)
    assert rc == 0
    assert ckpt.exists()

    payload = load_checkpoint_payload(ckpt, map_location="cpu")
    assert payload["model_config"]["attn_proj_dim"] == 4
    assert payload["model_config"]["embed_dim"] == 8

    model = SplitDecisionHeadSPLIT(**payload["model_config"])
    assert model.attn_proj_dim == 4
    assert model.q_proj.in_features == 8 and model.q_proj.out_features == 4
    model.load_state_dict(payload["model_state"], strict=True)


def test_mock_script_resume_round_trip_keeps_attn_proj_dim(tmp_path):
    mod = _load_mock_script_module()
    ckpt = tmp_path / "roundtrip.pt"
    argv = _base_script_args(tmp_path) + [
        "--attn-proj-dim", "4",
        "--epochs", "2",
        "--checkpoint-path", str(ckpt),
        "--save-every-epoch",
    ]
    rc = mod.main(argv)
    assert rc == 0
    assert ckpt.exists()

    payload = load_checkpoint_payload(ckpt, map_location="cpu")
    assert payload["model_config"]["attn_proj_dim"] == 4

    ckpt2 = tmp_path / "resumed.pt"
    resume_argv = _base_script_args(tmp_path) + [
        "--attn-proj-dim", "4",
        "--epochs", "3",
        "--resume-from", str(ckpt),
        "--checkpoint-path", str(ckpt2),
    ]
    rc2 = mod.main(resume_argv)
    assert rc2 == 0
    payload2 = load_checkpoint_payload(ckpt2, map_location="cpu")
    assert payload2["model_config"]["attn_proj_dim"] == 4
    assert payload2["model_config"]["embed_dim"] == 8


def test_mock_script_resume_rejects_incompatible_attn_proj_dim(tmp_path):
    mod = _load_mock_script_module()
    ckpt = tmp_path / "orig.pt"
    argv = _base_script_args(tmp_path) + ["--attn-proj-dim", "4", "--checkpoint-path", str(ckpt)]
    assert mod.main(argv) == 0

    bad_resume = _base_script_args(tmp_path) + [
        "--attn-proj-dim", "2",
        "--resume-from", str(ckpt),
        "--checkpoint-path", str(tmp_path / "bad.pt"),
    ]
    with pytest.raises(ValueError, match="model_config does not match"):
        mod.main(bad_resume)


def test_mock_script_resume_accepts_legacy_checkpoint_without_attn_proj_dim(tmp_path):
    mod = _load_mock_script_module()
    # Build a legacy checkpoint payload (pre-attn_proj_dim field) with default behavior.
    args = mod.build_arg_parser().parse_args(_base_script_args(tmp_path))
    cfg = mod._model_config(args)
    assert cfg["attn_proj_dim"] == 8  # default resolved
    legacy_cfg = dict(cfg)
    legacy_cfg.pop("attn_proj_dim", None)  # simulate pre-field checkpoint

    model = SplitDecisionHeadSPLIT(**cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tau_cfg = TauControllerConfig()
    payload = build_checkpoint_payload(
        model=model,
        optimizer=opt,
        epoch=0,
        global_step=1,
        tau_current=0.5,
        tau_controller=tau_cfg,
        seed=7,
        model_config=legacy_cfg,
        extra={"note": "legacy-no-attn-proj-dim"},
    )
    legacy_path = tmp_path / "legacy.pt"
    atomic_save_checkpoint(payload, legacy_path)

    # Resume with default CLI args (implicit embed_dim default) should be accepted.
    resume_argv = _base_script_args(tmp_path) + [
        "--resume-from", str(legacy_path),
        "--checkpoint-path", str(tmp_path / "resumed_legacy.pt"),
    ]
    rc = mod.main(resume_argv)
    assert rc == 0
    resumed = load_checkpoint_payload(tmp_path / "resumed_legacy.pt", map_location="cpu")
    # New checkpoints always record explicit attn_proj_dim.
    assert resumed["model_config"]["attn_proj_dim"] == 8

    # But explicitly requesting a different attn_proj_dim must NOT be silently accepted.
    bad_resume = _base_script_args(tmp_path) + [
        "--attn-proj-dim", "4",
        "--resume-from", str(legacy_path),
        "--checkpoint-path", str(tmp_path / "bad_legacy.pt"),
    ]
    with pytest.raises(ValueError, match="model_config does not match"):
        mod.main(bad_resume)
