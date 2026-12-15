"""Validate Patch-28 learned adapter against dense teacher and repeat×4 baseline.

Compares (when model/data/checkpoint available):
1) Dense teacher reference (frozen original InternVL2 path)
2) Repeat×4 baseline (naive baseline ONLY; not final adapter)
3) Learned Patch28ToMLP1Adapter (if checkpoint provided)

Reports shape/cosine/error/param/freeze/grad checks. Real-model results only when run.

Usage:
  python -B scripts/validate_m2_patch28_adapter_kaggle.py --synthetic_smoke --output_json /tmp/out.json
  python -B scripts/validate_m2_patch28_adapter_kaggle.py --tensor_dir /path/to/tensors --checkpoint /path/to/patch28_mlp1_adapter.pt

No dataset download. No secrets.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

try:
    import torch
except Exception as e:
    raise SystemExit(f"Missing dependency 'torch': {e}")
try:
    from transformers import AutoConfig, AutoModel
except Exception as e:
    raise SystemExit(f"Missing dependency 'transformers': {e}")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesplit.vision.dense_internvit_reference import DenseInternViTReference  # noqa: E402
from drivesplit.vision.multiscale_embeddings import InternViTMultiScalePatchEmbedder  # noqa: E402
from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision  # noqa: E402
from drivesplit.vision.sparse_projection_adapter import Patch28ToMLP1Adapter  # noqa: E402


def _cos_stats(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    p = torch.nn.functional.normalize(pred.float(), dim=-1)
    t = torch.nn.functional.normalize(target.float(), dim=-1)
    cos = (p * t).sum(dim=-1).reshape(-1)
    err = (pred.float() - target.float()).abs().reshape(-1)
    return {
        "mean_token_cosine": float(cos.mean().item()),
        "median_token_cosine": float(cos.median().item()),
        "mean_abs_error": float(err.mean().item()),
        "max_abs_error": float(err.max().item()),
    }


def _load_tensors(args: argparse.Namespace) -> List[torch.Tensor]:
    if args.synthetic_smoke:
        g = torch.Generator().manual_seed(args.seed)
        return [torch.randn(3, 448, 448, generator=g) for _ in range(args.num_samples)]
    if args.tensor_dir:
        paths = sorted([p for p in Path(args.tensor_dir).iterdir() if p.suffix.lower() in {".pt", ".pth"}])[: args.num_samples]
        out = []
        for p in paths:
            obj = torch.load(p, map_location="cpu")
            t = obj["pixel_values"] if isinstance(obj, dict) and "pixel_values" in obj else obj
            if t.ndim == 4:
                t = t[0]
            out.append(t.float())
        return out
    raise ValueError("Provide --tensor_dir or --synthetic_smoke")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default=os.environ.get("MODEL_ID", "OpenGVLab/InternVL2-1B"))
    ap.add_argument("--device", default=os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--tensor_dir", default="")
    ap.add_argument("--synthetic_smoke", action="store_true")
    ap.add_argument("--num_samples", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_json", default="")
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if args.dtype == "bf16":
        dtype = torch.bfloat16
    elif args.dtype == "fp16":
        dtype = torch.float16
    elif args.dtype == "fp32":
        dtype = torch.float32
    else:
        dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else (torch.float16 if device.type == "cuda" else torch.float32)

    samples = _load_tensors(args)
    if not samples:
        raise ValueError("No samples loaded")

    cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model_id, config=cfg, torch_dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True).eval().to(device)
    vm = model.vision_model
    for p in model.parameters():
        p.requires_grad = False

    embedder = InternViTMultiScalePatchEmbedder(vm.embeddings, supported_patch_sizes=(14, 28, 56)).to(device)
    dense = DenseInternViTReference(vision_model=vm, mlp1=model.mlp1, select_layer=int(getattr(model, "select_layer", -1)),
                                     downsample_ratio=float(getattr(model, "downsample_ratio", 0.5)), ps_version=str(getattr(model, "ps_version", "v2"))).to(device).eval()

    learned = Patch28ToMLP1Adapter(in_dim=int(getattr(vm.embeddings, "embed_dim", 1024)), out_dim=4096).to(device=device, dtype=dtype)
    ckpt_meta = None
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        learned.load_state_dict(ckpt["adapter_state_dict"], strict=True)
        ckpt_meta = {"epoch": ckpt.get("epoch"), "global_step": ckpt.get("global_step"), "config": ckpt.get("config")}
    learned.eval()

    m2_learned = MultiScaleSplitVision(cfg={"vision": {"embed_dim": int(getattr(vm.embeddings, "embed_dim", 1024)), "base_num_tokens": 256},
                                            "patchifier": {"use_pretrained_sparse_encoder": True, "use_patch28_mlp1_adapter": True, "pack_variable_length": False,
                                                           "select_layer": int(getattr(model, "select_layer", -1))}},
                                       embedder=embedder, vision_model=vm, mlp1=model.mlp1, patch28_mlp1_adapter=learned).to(device).eval()
    # repeat×4 baseline adapter (naive baseline only)
    baseline = torch.nn.Identity()
    results = {"model_id": args.model_id, "device": str(device), "dtype": str(dtype), "num_samples": len(samples), "synthetic_smoke": bool(args.synthetic_smoke), "checkpoint": args.checkpoint or None, "checkpoint_meta": ckpt_meta, "samples": []}

    # gradient/freeze check on one sample (adapter should receive grads; model/mlp1 frozen)
    learned.train()
    for p in learned.parameters():
        if p.grad is not None:
            p.grad = None
    x0 = samples[0].unsqueeze(0).to(device=device, dtype=dtype)
    with torch.no_grad():
        teacher0 = dense(x0, require_mlp1=True)
        target0 = teacher0.pixel_shuffled_tokens.float()
    ego = torch.zeros(1, 2, device=device, dtype=torch.float32)
    tps = torch.zeros(1, 2, 2, device=device, dtype=torch.float32)
    out0 = m2_learned(x0, ego, tps, rho=1.0)
    pred0 = out0.aux_timing["patch28_pre_mlp1_tokens"]
    loss = (pred0.float() - target0).pow(2).mean()
    loss.backward()
    grad_nonzero = any((p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0) for p in learned.parameters())
    frozen_ok = all((not p.requires_grad) for p in model.parameters()) and all((not p.requires_grad) for p in dense.parameters())
    learned.zero_grad(set_to_none=True)
    learned.eval()

    for i, s in enumerate(samples):
        x = s.unsqueeze(0).to(device=device, dtype=dtype)
        with torch.inference_mode():
            teacher = dense(x, require_mlp1=True)
            # student hidden states via M2 encoder path
            out_learned = m2_learned(x, ego, tps, rho=1.0)
            learned_pre = out_learned.aux_timing["patch28_pre_mlp1_tokens"]
            learned_post = out_learned.aux_timing["projected_tokens"]
            hidden = out_learned.tokens  # [1,256,1024]
            # repeat×4 baseline ONLY (naive): repeat 1024-d token 4 times to 4096
            repeat_pre = hidden.repeat_interleave(4, dim=-1)
            repeat_post = model.mlp1(repeat_pre)
        rec = {
            "sample_index": i,
            "teacher_pre_shape": list(teacher.pixel_shuffled_tokens.shape),
            "teacher_post_shape": list(teacher.projected_tokens.shape),
            "student_hidden_shape": list(hidden.shape),
            "learned_pre_shape": list(learned_pre.shape),
            "learned_post_shape": list(learned_post.shape),
            "repeat_pre_shape": list(repeat_pre.shape),
            "repeat_post_shape": list(repeat_post.shape),
            "learned_pre_vs_teacher": _cos_stats(learned_pre, teacher.pixel_shuffled_tokens),
            "learned_post_vs_teacher": _cos_stats(learned_post, teacher.projected_tokens),
            "repeat_pre_vs_teacher": _cos_stats(repeat_pre, teacher.pixel_shuffled_tokens),
            "repeat_post_vs_teacher": _cos_stats(repeat_post, teacher.projected_tokens),
        }
        results["samples"].append(rec)

    def avg(key: str, metric: str) -> float:
        vals = [s[key][metric] for s in results["samples"]]
        return float(sum(vals) / len(vals))

    results["summary"] = {
        "learned_mean_token_cosine_pre": avg("learned_pre_vs_teacher", "mean_token_cosine"),
        "learned_mean_token_cosine_post": avg("learned_post_vs_teacher", "mean_token_cosine"),
        "repeat_mean_token_cosine_pre": avg("repeat_pre_vs_teacher", "mean_token_cosine"),
        "repeat_mean_token_cosine_post": avg("repeat_post_vs_teacher", "mean_token_cosine"),
        "learned_mean_abs_error_pre": avg("learned_pre_vs_teacher", "mean_abs_error"),
        "repeat_mean_abs_error_pre": avg("repeat_pre_vs_teacher", "mean_abs_error"),
        "adapter_param_count": sum(p.numel() for p in learned.parameters()),
        "adapter_grad_nonzero_observed": bool(grad_nonzero),
        "teacher_and_mlp1_frozen": bool(frozen_ok),
    }
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"OUTPUT_JSON={out}")
    print("VALIDATION_SUMMARY=" + json.dumps(results["summary"]))
    if args.synthetic_smoke:
        print("RESULT_LABEL=SYNTHETIC_SMOKE_ONLY_NOT_REAL_VALIDATION")
    else:
        print("RESULT_LABEL=REAL_DATA_VALIDATION_RUN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
