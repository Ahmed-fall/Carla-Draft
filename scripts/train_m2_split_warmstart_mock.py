#!/usr/bin/env python
"""Synthetic-only D4 SPLIT warm-start training (HEAD-ONLY).

This script trains `SplitDecisionHeadSPLIT` on deterministic synthetic
parent/child features. It is intentionally limited:
- synthetic data only (no datasets, no model weights, no network)
- head-only training (no ViT/InternViT fine-tuning)
- no SimLingo/CARLA/M6 DataLoader initialization

It is NOT a real D4 warm-start on SimLingo and does not claim effectiveness.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict

try:
    import torch
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "PyTorch is required to run this synthetic warm-start script. "
        f"Import error: {e}"
    )

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesplit.vision.decision_head_split import SplitDecisionHeadSPLIT  # noqa: E402
from drivesplit.vision.split_warmstart import (  # noqa: E402
    TauControllerConfig,
    WARMSTART_TASK,
    atomic_save_checkpoint,
    build_checkpoint_payload,
    build_synthetic_split_batch,
    load_checkpoint_into,
    load_checkpoint_payload,
    maybe_update_tau_after_step,
    run_warmstart_step,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _positive_int(name: str, value: int) -> int:
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{name} must be > 0")
    return int(value)


def _non_negative_int(name: str, value: int) -> int:
    if value < 0:
        raise argparse.ArgumentTypeError(f"{name} must be >= 0")
    return int(value)


def _finite_float(name: str, value: float) -> float:
    v = float(value)
    if not math_isfinite(v):
        raise argparse.ArgumentTypeError(f"{name} must be finite")
    return v


def math_isfinite(value: float) -> bool:
    # Local helper to avoid shadowing issues and keep error messages clear.
    return value == value and value not in (float("inf"), float("-inf"))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Synthetic-only, head-only D4 SPLIT warm-start trainer for "
            "SplitDecisionHeadSPLIT. Uses deterministic synthetic parent/child "
            "features; does NOT load datasets/model weights and does NOT "
            "fine-tune ViT/InternViT."
        )
    )
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--steps-per-epoch", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-parents", type=int, default=8)
    p.add_argument("--embed-dim", type=int, default=32)
    p.add_argument(
        "--attn-proj-dim",
        type=int,
        default=None,
        help=(
            "Faithful SPLIT head attention projection dimension. "
            "Default: embed_dim (preserves pre-existing constructor behavior)."
        ),
    )
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--mlp-hidden-dim", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tau-init", type=float, default=0.5)
    p.add_argument("--target-rho", type=float, default=0.5)
    p.add_argument("--eta-tau", type=float, default=1e-3)
    p.add_argument("--tau-min", type=float, default=0.0)
    p.add_argument("--tau-max", type=float, default=1.0)
    p.add_argument("--tau-update-every", type=int, default=1)
    p.add_argument("--checkpoint-path", type=str, default="")
    p.add_argument("--resume-from", type=str, default="")
    p.add_argument("--save-every-epoch", action="store_true")
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--dtype", type=str, default="float32", choices=["float32", "float64"])
    return p


def _resolve_attn_proj_dim(args: argparse.Namespace) -> int:
    # Pre-existing behavior: SplitDecisionHeadSPLIT default is attn_proj_dim=None -> embed_dim.
    # Resolve to an explicit int so checkpoint metadata is unambiguous and resumable.
    if args.attn_proj_dim is None:
        return int(args.embed_dim)
    return int(args.attn_proj_dim)


def _validate_args(args: argparse.Namespace) -> None:
    _positive_int("epochs", args.epochs)
    _positive_int("steps_per_epoch", args.steps_per_epoch)
    _positive_int("batch_size", args.batch_size)
    _positive_int("num_parents", args.num_parents)
    _positive_int("embed_dim", args.embed_dim)
    _positive_int("num_heads", args.num_heads)
    _positive_int("mlp_hidden_dim", args.mlp_hidden_dim)
    _positive_int("tau_update_every", args.tau_update_every)
    _positive_int("log_every", args.log_every)
    _non_negative_int("seed", args.seed)
    if args.embed_dim % args.num_heads != 0:
        raise ValueError("embed_dim must be divisible by num_heads")
    attn_proj_dim = _resolve_attn_proj_dim(args)
    _positive_int("attn_proj_dim", attn_proj_dim)
    if attn_proj_dim % args.num_heads != 0:
        raise ValueError("attn_proj_dim must be divisible by num_heads")
    for name in ("dropout", "lr", "weight_decay", "tau_init", "target_rho", "eta_tau", "tau_min", "tau_max"):
        _finite_float(name, getattr(args, name))
    if not (0.0 <= args.dropout < 1.0):
        raise ValueError("dropout must be in [0,1)")
    if args.lr <= 0.0:
        raise ValueError("lr must be > 0")
    if args.weight_decay < 0.0:
        raise ValueError("weight_decay must be >= 0")
    if not (0.0 <= args.tau_init <= 1.0):
        raise ValueError("tau_init must be within [0,1] for synthetic demo")
    if not (0.0 <= args.target_rho <= 1.0):
        raise ValueError("target_rho must be within [0,1]")
    if args.eta_tau <= 0.0:
        raise ValueError("eta_tau must be > 0")
    if not (0.0 <= args.tau_min <= 1.0 and 0.0 <= args.tau_max <= 1.0):
        raise ValueError("tau_min/tau_max must be within [0,1]")
    if args.tau_min > args.tau_max:
        raise ValueError("tau_min must be <= tau_max")
    if args.tau_init < args.tau_min or args.tau_init > args.tau_max:
        raise ValueError("tau_init must be within [tau_min,tau_max]")
    if args.dtype not in {"float32", "float64"}:
        raise ValueError("dtype must be float32 or float64")


def _dtype_from_name(name: str) -> torch.dtype:
    return torch.float32 if name == "float32" else torch.float64


def _model_config(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "embed_dim": int(args.embed_dim),
        "attn_proj_dim": _resolve_attn_proj_dim(args),
        "num_heads": int(args.num_heads),
        "mlp_hidden_dim": int(args.mlp_hidden_dim),
        "dropout": float(args.dropout),
        "use_driving_context": False,
        "context_dim": 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _validate_args(args)

    device = torch.device(args.device)
    dtype = _dtype_from_name(args.dtype)
    _set_seed(args.seed)

    model = SplitDecisionHeadSPLIT(**_model_config(args)).to(device=device, dtype=dtype)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    tau_controller = TauControllerConfig(
        target_rho=float(args.target_rho),
        eta_tau=float(args.eta_tau),
        bounds=(float(args.tau_min), float(args.tau_max)),
        bounds_policy="clip",
        update_every_step=int(args.tau_update_every),
    )

    start_epoch = 0
    global_step = 0
    tau_current = float(args.tau_init)

    if args.resume_from:
        payload = load_checkpoint_payload(args.resume_from, map_location=device)
        ck_cfg = dict(payload["model_config"])
        expected = _model_config(args)
        # Explicit backward-compat rule for checkpoints created before attn_proj_dim existed:
        # pre-field script always used SplitDecisionHeadSPLIT default (None -> embed_dim).
        # We normalize ONLY the missing field to embed_dim; any other mismatch is rejected.
        if "attn_proj_dim" not in ck_cfg:
            if "embed_dim" not in ck_cfg:
                raise ValueError(
                    "resume checkpoint model_config missing embed_dim; cannot infer legacy attn_proj_dim"
                )
            ck_cfg["attn_proj_dim"] = int(ck_cfg["embed_dim"])
        # Normalize integer fields for strict comparison.
        for k in ("embed_dim", "attn_proj_dim", "num_heads", "mlp_hidden_dim", "context_dim"):
            if k in ck_cfg:
                ck_cfg[k] = int(ck_cfg[k])
        if "dropout" in ck_cfg:
            ck_cfg["dropout"] = float(ck_cfg["dropout"])
        if ck_cfg != expected:
            raise ValueError(
                "resume model_config does not match CLI model config: "
                f"checkpoint={payload['model_config']} normalized={ck_cfg} expected={expected}"
            )
        restored = load_checkpoint_into(payload=payload, model=model, optimizer=optimizer, strict=True)
        start_epoch = int(restored["epoch"]) + 1
        global_step = int(restored["global_step"])
        tau_current = float(restored["tau_current"])
        print(
            f"RESUMED task={payload.get('task')} epoch={restored['epoch']} "
            f"global_step={global_step} tau={tau_current:.6f}"
        )

    print(
        "SYNTHETIC_WARMSTART_START "
        f"task={WARMSTART_TASK} synthetic_only=true head_only=true "
        f"epochs={args.epochs} steps_per_epoch={args.steps_per_epoch} "
        f"B={args.batch_size} P={args.num_parents} D={args.embed_dim} seed={args.seed}"
    )

    last_metrics: Dict[str, Any] = {}
    for epoch in range(start_epoch, args.epochs):
        for step_in_epoch in range(args.steps_per_epoch):
            # Deterministic synthetic batch per global step.
            batch = build_synthetic_split_batch(
                batch_size=args.batch_size,
                num_parents=args.num_parents,
                embed_dim=args.embed_dim,
                seed=args.seed + global_step,
                device=device,
                dtype=dtype,
            )
            result = run_warmstart_step(
                model=model,
                optimizer=optimizer,
                parent_embeds=batch["parent_embeds"],
                child_embeds=batch["child_embeds"],
                tau_split=tau_current,
                train=True,
            )
            metrics = result["metrics"]

            # Tau update AFTER completed step; measured fraction is documented as
            # synthetic-demo proxy (mean predicted split probability).
            tau_update = maybe_update_tau_after_step(
                tau_current=tau_current,
                step_index=global_step,
                measured_fraction=metrics["mean_split_probability"],
                cfg=tau_controller,
            )
            tau_current = float(tau_update["tau_after"])

            record = {
                "epoch": epoch,
                "step_in_epoch": step_in_epoch,
                "global_step": global_step,
                "loss": metrics["loss"],
                "mean_split_probability": metrics["mean_split_probability"],
                "target_split_fraction": metrics["target_split_fraction"],
                "tau_used": metrics["tau_used"],
                "tau_next": tau_current,
                "tau_updated": bool(tau_update["updated"]),
            }
            last_metrics = record
            if (global_step % args.log_every) == 0:
                print("STEP " + json.dumps(record, sort_keys=True))

            global_step += 1

        if args.checkpoint_path and (args.save_every_epoch or epoch == args.epochs - 1):
            payload = build_checkpoint_payload(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                tau_current=tau_current,
                tau_controller=tau_controller,
                seed=args.seed,
                model_config=_model_config(args),
                extra={
                    "script": "scripts/train_m2_split_warmstart_mock.py",
                    "synthetic_only": True,
                    "head_only": True,
                    "tau_measurement": "mean_predicted_split_probability_synthetic_proxy",
                },
            )
            out = atomic_save_checkpoint(payload, args.checkpoint_path)
            print(f"CHECKPOINT_SAVED epoch={epoch} global_step={global_step} path={out}")

    print("SYNTHETIC_WARMSTART_DONE " + json.dumps(last_metrics, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
