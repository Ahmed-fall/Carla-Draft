#!/usr/bin/env python
"""Real-data (M6 shard) D4 SPLIT warm-start pipeline for M2 (HEAD-ONLY).

This script is the real-data pipeline entrypoint. It REUSES the M6-owned
offline dataloader contract (`drivesplit.profiling.dataloader.build_offline_dataloader`
/ `SimLingoOfflineDataset`) and does NOT implement shard decoding or shard creation.

What it does (when real shard + deps are available):
- Loads M6 offline shard via the shared dataloader (one epoch).
- Builds parent/child features for the SPLIT decision head using M2 embedding/selection
  components (no ViT/LLM fine-tuning).
- Computes cosine-dissimilarity pseudo-labels (D4) and trains SplitDecisionHeadSPLIT only.
- Saves checkpoint with metadata (epoch, data identity/config, seed, tau).

If the 10K shard / M6 decoder is unavailable, this script fails clearly (or can run
`--smoke-synthetic-pipeline` to validate the pipeline wiring only; NOT a real warm-start).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict

try:
    import torch
except ImportError as e:  # pragma: no cover
    raise SystemExit(f"PyTorch is required for this script. Import error: {e}")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesplit.profiling.dataloader import build_offline_dataloader  # noqa: E402
from drivesplit.vision.decision_head_split import SplitDecisionHeadSPLIT  # noqa: E402
from drivesplit.vision.multiscale_embeddings import InternViTMultiScalePatchEmbedder  # noqa: E402
from drivesplit.vision.split_warmstart import (  # noqa: E402
    TauControllerConfig,
    atomic_save_checkpoint,
    build_checkpoint_payload,
    generate_split_targets,
    maybe_update_tau_after_step,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_model_cfg(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "embed_dim": int(args.embed_dim),
        "num_heads": int(args.num_heads),
        "mlp_hidden_dim": int(args.mlp_hidden_dim),
        "dropout": float(args.dropout),
        "use_driving_context": False,
        "context_dim": 0,
        "attn_proj_dim": int(args.attn_proj_dim),
        "preset": args.preset,
    }


def _make_head(args: argparse.Namespace) -> SplitDecisionHeadSPLIT:
    return SplitDecisionHeadSPLIT(
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        mlp_hidden_dim=args.mlp_hidden_dim,
        dropout=args.dropout,
        use_driving_context=False,
        context_dim=0,
        attn_proj_dim=args.attn_proj_dim,
        preset=args.preset,
    )


def _extract_parent_child_from_images(images: torch.Tensor, embedder: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 56-parent / 28-child features from M2 multiscale embeddings.

    images: [B,T,3,H,W] or [B,3,H,W] (as provided by M6 schema / synthetic schema).
    Uses embedding outputs only (no ViT encoder, no LLM). Head-only warmstart.
    """
    if images.ndim == 5:
        # [B,T,3,H,W] -> use first tile for warmstart feature extraction (deterministic).
        x = images[:, 0]
    elif images.ndim == 4:
        x = images
    else:
        raise ValueError(f"Unsupported images shape {tuple(images.shape)}")
    # Parent = 56 tokens (super), children = 4x28 tokens per 56 parent.
    out56 = embedder.forward_embeddings(x, patch_size=56)
    out28 = embedder.forward_embeddings(x, patch_size=28)
    parent = out56.patch_embeds  # [B,N56,D]
    coarse = out28.patch_embeds  # [B,N28,D]
    b, n56, d = parent.shape
    # 56 grid is (H/56,W/56), 28 grid is (H/28,W/28)=2x. For 448x448: 8x8 and 16x16.
    sh = int(math.sqrt(n56))
    sw = n56 // sh
    if sh * sw != n56:
        raise ValueError(f"Non-square 56 grid not supported: N56={n56}")
    ch, cw = sh * 2, sw * 2
    if coarse.shape[1] != ch * cw:
        raise ValueError(f"28 token count {coarse.shape[1]} incompatible with 56 grid {sh}x{sw}")
    children = []
    for sr in range(sh):
        for sc in range(sw):
            idxs = [(2 * sr + dr) * cw + (2 * sc + dc) for dr in range(2) for dc in range(2)]
            children.append(coarse[:, idxs, :])  # [B,4,D]
    child = torch.stack(children, dim=1)  # [B,N56,4,D]
    return parent, child


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Real-data M2 SPLIT warm-start (head-only, M6 shard).")
    ap.add_argument("--data-dir", default="data/simlingo_10k", help="M6 offline shard dir (must contain index.jsonl)")
    ap.add_argument("--synthetic", action="store_true", help="Use SyntheticOfflineDataset (pipeline smoke only; NOT real warm-start)")
    ap.add_argument("--smoke-synthetic-pipeline", action="store_true", help="Alias for --synthetic (explicitly non-real)")
    ap.add_argument("--num-synthetic", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tau-init", type=float, default=0.5)
    ap.add_argument("--target-rho", type=float, default=0.7)
    ap.add_argument("--eta-tau", type=float, default=1e-3)
    ap.add_argument("--embed-dim", type=int, default=1024)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--mlp-hidden-dim", type=int, default=192)
    ap.add_argument("--attn-proj-dim", type=int, default=160)
    ap.add_argument("--preset", default="plan_1m")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--checkpoint-path", default="")
    ap.add_argument("--save-metrics-json", default="")
    args = ap.parse_args(argv)

    if args.smoke_synthetic_pipeline:
        args.synthetic = True
    if args.epochs != 1:
        print(f"WARNING: plan requires one-epoch warm-start; got --epochs={args.epochs}")

    _set_seed(args.seed)
    device = torch.device(args.device)
    cfg = {
        "experiment": {"default_seed": args.seed},
        "vision": {"image_size": [448, 448], "num_tiles": 2},
        "profiling": {"batch_size": args.batch_size, "max_frames": args.max_frames, "num_workers": 0},
        "paths": {"offline_data_dir": args.data_dir},
    }

    try:
        loader = build_offline_dataloader(cfg, synthetic=bool(args.synthetic), num_synthetic=args.num_synthetic, shuffle=False)
    except FileNotFoundError as e:
        # Clear blocker for real shard.
        raise SystemExit(
            "REAL WARM-START BLOCKED: M6 offline shard/index not available. "
            f"Expected index at {Path(args.data_dir) / 'index.jsonl'}. "
            "Provide the M6 10K shard/index, then rerun: "
            f"python scripts/train_m2_split_warmstart_real.py --data-dir {args.data_dir} --epochs 1 --checkpoint-path <out.pt>. "
            f"Original error: {e}"
        )
    except NotImplementedError as e:
        raise SystemExit(
            "REAL WARM-START BLOCKED: M6 SimLingoOfflineDataset.__getitem__ is not implemented yet. "
            "This script reuses M6 dataloader ownership and cannot decode shards itself. "
            f"Original error: {e}"
        )

    # Build lightweight embedder (real run requires pretrained InternViT embeddings).
    embedder = None
    try:
        from transformers import AutoModel  # type: ignore
        model_id = os.environ.get("MODEL_ID", "OpenGVLab/InternVL2-1B")
        m = AutoModel.from_pretrained(model_id, torch_dtype=torch.float32, trust_remote_code=True).eval()
        embedder = InternViTMultiScalePatchEmbedder(m.vision_model.embeddings, supported_patch_sizes=(14, 28, 56)).to(device)
        del m
    except Exception as e:
        if not args.synthetic:
            raise SystemExit(
                "REAL WARM-START BLOCKED: could not load pretrained InternViT embeddings for feature extraction. "
                "Set up transformers/model weights and rerun. "
                f"Original error: {e}"
            )
        raise SystemExit(
            "SYNTHETIC PIPELINE SMOKE BLOCKED: this pipeline needs a real/pretrained embedder to extract 14/28/56 features. "
            "Use tests/test_m2_split_warmstart.py for synthetic unit coverage of head math/checkpointing. "
            f"Original error: {e}"
        )

    head = _make_head(args).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    tau = float(args.tau_init)
    tau_cfg = TauControllerConfig(target_rho=float(args.target_rho), eta_tau=float(args.eta_tau), bounds=(0.0, 1.0), bounds_policy="clip", update_every_step=1)

    global_step = 0
    last = {}
    for epoch in range(args.epochs):
        for batch in loader:
            if "images" not in batch:
                raise KeyError(
                    "M6 batch missing required key 'images'. Expected M6/SyntheticOfflineDataset schema with "
                    "keys including 'images' [B,T,3,H,W] or [B,3,H,W]. "
                    f"Got keys={list(batch.keys())}"
                )
            images = batch["images"].to(device)
            parent, child = _extract_parent_child_from_images(images, embedder)
            parent = parent.detach()
            child = child.detach()
            targets = generate_split_targets(parent_embeds=parent, child_embeds=child, tau_split=tau)
            probs = head(parent, child)
            loss = torch.nn.functional.binary_cross_entropy(probs, targets["labels_float"].to(device=probs.device, dtype=probs.dtype))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            measured = float(probs.detach().mean().item())
            upd = maybe_update_tau_after_step(tau_current=tau, step_index=global_step, measured_fraction=measured, cfg=tau_cfg)
            tau = float(upd["tau_after"])
            last = {
                "epoch": epoch,
                "global_step": global_step,
                "loss": float(loss.detach().item()),
                "mean_split_probability": measured,
                "target_split_fraction": float(targets["labels_float"].mean().item()),
                "tau_next": tau,
            }
            global_step += 1
        if args.checkpoint_path:
            payload = build_checkpoint_payload(
                model=head,
                optimizer=opt,
                epoch=epoch,
                global_step=global_step,
                tau_current=tau,
                tau_controller=tau_cfg,
                seed=args.seed,
                model_config=_build_model_cfg(args),
                extra={"script": "scripts/train_m2_split_warmstart_real.py", "data_dir": args.data_dir, "synthetic_pipeline_smoke": bool(args.synthetic)},
            )
            atomic_save_checkpoint(payload, args.checkpoint_path)
    if args.save_metrics_json:
        Path(args.save_metrics_json).write_text(json.dumps(last, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ok", "synthetic_pipeline_smoke": bool(args.synthetic), "last": last}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
