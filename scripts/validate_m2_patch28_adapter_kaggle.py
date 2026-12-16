"""Validate Patch-28 learned adapter against dense teacher and Repeat×4 baseline.

Modes:
- repeat_only: evaluate Repeat×4 baseline only (no learned adapter instantiated/evaluated)
- learned: evaluate learned checkpoint AND Repeat×4 on identical samples

Data sources:
- --split_manifest + --image_root (streaming/batched image manifest; recommended for fixed split)
- --tensor_dir
- --synthetic_smoke

No dataset download. No secrets. No full training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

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
from drivesplit.vision.simlingo_weights import (  # noqa: E402
    compute_file_sha256,
    load_simlingo_vision_weights_into_internvl,
    make_repeat_x4_adapter,
)

EXPECTED_MANIFEST_SHA256 = "9985ad7bed9ce803a3044b20f0724042e0db26be13fd30de3fb4e9e6df70c122"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _pil_rgb_resize_to_tensor(path: Path, image_size: int, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    try:
        from PIL import Image  # type: ignore
    except Exception as e:
        raise RuntimeError(f"Pillow is required for image loading: {e}")
    import numpy as np

    img = Image.open(path).convert("RGB").resize((image_size, image_size))
    x = torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1).float() / 255.0
    mean_t = torch.tensor(list(mean), dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(list(std), dtype=torch.float32).view(3, 1, 1)
    x = (x - mean_t) / std_t
    return x.contiguous()


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_split_manifest(
    manifest_path: Path,
    image_root: Path,
    *,
    split: str = "validation_images",
    expected_sha256: str = EXPECTED_MANIFEST_SHA256,
    expected_count: Optional[int] = None,
    allow_unexpected_sha256: bool = False,
) -> Dict[str, Any]:
    manifest_path = Path(manifest_path)
    image_root = Path(image_root)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")
    if not image_root.exists():
        raise FileNotFoundError(f"Image root not found: {image_root}")
    actual_sha256 = compute_file_sha256(manifest_path)
    if not allow_unexpected_sha256 and actual_sha256.lower() != expected_sha256.lower():
        raise ValueError(
            "Split manifest SHA256 mismatch (refusing to use a different split). "
            f"expected={expected_sha256.lower()} actual={actual_sha256.lower()} path={manifest_path}"
        )
    manifest = _read_json(manifest_path)
    for key in ("train_images", "validation_images"):
        if key not in manifest:
            raise ValueError(f"Split manifest missing required key: {key}")
    train_names = manifest["train_images"]
    val_names = manifest["validation_images"]
    if not isinstance(train_names, list) or not isinstance(val_names, list):
        raise ValueError("train_images and validation_images must be lists")
    train_set = set(train_names)
    val_set = set(val_names)
    if len(train_set) != len(train_names):
        raise ValueError("train_images contains duplicates")
    if len(val_set) != len(val_names):
        raise ValueError("validation_images contains duplicates")
    overlap = train_set & val_set
    if overlap:
        raise ValueError(f"train/validation overlap detected ({len(overlap)}) sample={sorted(list(overlap))[:5]}")

    names = train_names if split == "train_images" else val_names
    if split not in ("train_images", "validation_images"):
        raise ValueError("split must be train_images or validation_images")
    if expected_count is not None and len(names) != int(expected_count):
        raise ValueError(f"Expected {expected_count} {split}, got {len(names)}")
    paths: List[Path] = []
    for i, name in enumerate(names):
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{split}[{i}] must be a non-empty string")
        p = image_root / name
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Manifest image missing: {p}")
        paths.append(p)
    return {
        "manifest_path": str(manifest_path),
        "manifest_sha256": actual_sha256.lower(),
        "split_type": manifest.get("split_type"),
        "manifest_seed": manifest.get("seed"),
        "train_count": len(train_names),
        "val_count": len(val_names),
        "selected_split": split,
        "selected_count": len(paths),
        "paths": paths,
    }


def _iter_tensor_paths(args: argparse.Namespace) -> List[Path]:
    paths = sorted([p for p in Path(args.tensor_dir).iterdir() if p.suffix.lower() in {".pt", ".pth"}])
    if args.num_samples > 0:
        paths = paths[: args.num_samples]
    return paths


def _iter_batches(paths: Sequence[Path], batch_size: int, loader) -> Iterator[torch.Tensor]:
    batch: List[torch.Tensor] = []
    for p in paths:
        batch.append(loader(p))
        if len(batch) >= batch_size:
            yield torch.stack(batch, dim=0)
            batch = []
    if batch:
        yield torch.stack(batch, dim=0)


def _cos_stats_sum(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    # returns sums over tokens for sample-weighted aggregation (B assumed 1 or N tokens)
    p = torch.nn.functional.normalize(pred.float(), dim=-1)
    t = torch.nn.functional.normalize(target.float(), dim=-1)
    cos = (p * t).sum(dim=-1)
    err = (pred.float() - target.float()).abs()
    return {
        "cos_sum": float(cos.sum().item()),
        "cos_count": int(cos.numel()),
        "abs_sum": float(err.sum().item()),
        "abs_count": int(err.numel()),
        "max_abs_error": float(err.max().item()),
        "min_cosine": float(cos.min().item()),
    }


def _finalize_stats(acc: Dict[str, float]) -> Dict[str, float]:
    cos_count = max(int(acc.get("cos_count", 0)), 1)
    abs_count = max(int(acc.get("abs_count", 0)), 1)
    return {
        "mean_token_cosine": float(acc.get("cos_sum", 0.0) / cos_count),
        "mean_abs_error": float(acc.get("abs_sum", 0.0) / abs_count),
        "max_abs_error": float(acc.get("max_abs_error", 0.0)),
        "min_cosine": float(acc.get("min_cosine", 1.0)),
        "token_count": int(acc.get("cos_count", 0)),
    }

def _acc_init() -> Dict[str, float]:
    return {"cos_sum": 0.0, "cos_count": 0, "abs_sum": 0.0, "abs_count": 0, "max_abs_error": 0.0, "min_cosine": 1.0}


def _acc_add(acc: Dict[str, float], part: Dict[str, float]) -> None:
    acc["cos_sum"] += float(part["cos_sum"])
    acc["cos_count"] += int(part["cos_count"])
    acc["abs_sum"] += float(part["abs_sum"])
    acc["abs_count"] += int(part["abs_count"])
    acc["max_abs_error"] = max(float(acc["max_abs_error"]), float(part["max_abs_error"]))
    if int(acc.get("cos_count", 0)) == 0 and int(part["cos_count"]) > 0:
        acc["min_cosine"] = float(part["min_cosine"])
    elif int(part["cos_count"]) > 0:
        acc["min_cosine"] = min(float(acc["min_cosine"]), float(part["min_cosine"]))


def _load_tensor_file_for_eval(path: Path) -> torch.Tensor:
    obj = torch.load(path, map_location="cpu")
    t = obj["pixel_values"] if isinstance(obj, dict) and "pixel_values" in obj else obj
    if isinstance(obj, dict) and not isinstance(t, torch.Tensor):
        # try common keys
        for k in ("image", "tensor", "pixel_value"):
            if k in obj and isinstance(obj[k], torch.Tensor):
                t = obj[k]
                break
    if not isinstance(t, torch.Tensor):
        raise ValueError(f"Unsupported tensor payload in {path}: {type(obj).__name__}")
    if t.ndim == 4:
        t = t[0]
    if t.ndim != 3 or tuple(t.shape) != (3, 448, 448):
        raise ValueError(f"Expected tensor [3,448,448] in {path}, got {tuple(t.shape)}")
    return t.float().contiguous()


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Validate M2 Patch-28 adapter vs Repeat×4 baseline (feature-space).")
    ap.add_argument("--model_id", default=os.environ.get("MODEL_ID", "OpenGVLab/InternVL2-1B"))
    ap.add_argument("--simlingo_checkpoint", default="", help="Optional SimLingo checkpoint path (identity/loader input).")
    ap.add_argument("--load_simlingo_weights", action="store_true", help="Load SimLingo vision+mlp1 weights into HF model before eval (strict).")
    ap.add_argument("--weights_tag", default="", help="Weights identity tag to record in output.")
    ap.add_argument("--device", default=os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--mode", default="auto", choices=["auto", "repeat_only", "learned"], help="repeat_only does not instantiate/evaluate learned adapter.")
    ap.add_argument("--checkpoint", default="", help="Learned Patch28 adapter checkpoint (.pt). Required for --mode learned.")
    ap.add_argument("--tensor_dir", default="")
    ap.add_argument("--split_manifest", default="", help="JSON split manifest with train_images/validation_images.")
    ap.add_argument("--image_root", default="", help="Root directory containing manifest image filenames.")
    ap.add_argument("--manifest_split", default="validation_images", choices=["train_images", "validation_images"])
    ap.add_argument("--expected_manifest_sha256", default=EXPECTED_MANIFEST_SHA256)
    ap.add_argument("--allow_unexpected_manifest_sha256", action="store_true")
    ap.add_argument("--expected_count", type=int, default=700, help="Expected sample count for selected manifest split (default: 700 for full validation).")
    ap.add_argument("--synthetic_smoke", action="store_true")
    ap.add_argument("--num_samples", type=int, default=0, help="Optional explicit limit for smoke/partial runs (0 means all available). When set, run is labeled partial/smoke and not full validation.")
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--image_size", type=int, default=448)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_json", default="")
    return ap.parse_args()


def _resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device.type == "cuda":
        return torch.float16
    return torch.float32


def _resolve_mode(args: argparse.Namespace) -> str:
    mode = args.mode
    if mode == "auto":
        mode = "learned" if args.checkpoint else "repeat_only"
    if mode == "learned" and not args.checkpoint:
        raise ValueError("--mode learned requires --checkpoint")
    if mode == "repeat_only" and args.checkpoint:
        raise ValueError("--mode repeat_only does not accept --checkpoint (use --mode learned)")
    return mode


def _build_eval_source(args: argparse.Namespace) -> Tuple[str, Dict[str, Any], List[Path]]:
    if args.synthetic_smoke:
        n = max(1, int(args.num_samples)) if args.num_samples and args.num_samples > 0 else 4
        # synthetic samples represented as pseudo-paths are not used; handled separately.
        return "synthetic_smoke", {
            "selected_count": n,
            "expected_count": None,
            "is_partial_validation": True,
            "validation_scope": "synthetic_smoke",
            "split_manifest_sha256": None,
        }, []
    if args.split_manifest:
        if not args.image_root:
            raise ValueError("--image_root is required with --split_manifest")
        expected_count = int(args.expected_count) if args.expected_count is not None else None
        if expected_count is not None and expected_count <= 0:
            raise ValueError("--expected_count must be positive in manifest mode (default 700)")
        split = load_split_manifest(
            Path(args.split_manifest),
            Path(args.image_root),
            split=args.manifest_split,
            expected_sha256=args.expected_manifest_sha256,
            expected_count=expected_count,
            allow_unexpected_sha256=bool(args.allow_unexpected_manifest_sha256),
        )
        full_paths = list(split["paths"])
        requested_num_samples = int(args.num_samples) if args.num_samples and args.num_samples > 0 else 0
        is_partial = requested_num_samples > 0 and requested_num_samples < len(full_paths)
        if requested_num_samples > 0:
            paths = full_paths[:requested_num_samples]
        else:
            paths = full_paths
        # Full validation must evaluate all expected images.
        if not is_partial and expected_count is not None and len(paths) != expected_count:
            raise ValueError(
                f"Full validation requires exactly {expected_count} images; got {len(paths)}. "
                "Use --num_samples only for explicit partial/smoke validation."
            )
        if is_partial:
            print(f"WARNING=PARTIAL_VALIDATION selected_count={len(paths)} expected_count={expected_count} full_count={len(full_paths)}")
        split = {
            **split,
            "expected_count": expected_count,
            "selected_count": len(paths),
            "full_manifest_count": len(full_paths),
            "is_partial_validation": bool(is_partial),
            "validation_scope": "partial_smoke" if is_partial else "full_manifest_validation",
            "requested_num_samples": requested_num_samples or None,
        }
        return "split_manifest_images", split, paths
    if args.tensor_dir:
        paths = _iter_tensor_paths(args)
        if not paths:
            raise ValueError(f"No tensor files found in {args.tensor_dir}")
        requested_num_samples = int(args.num_samples) if args.num_samples and args.num_samples > 0 else 0
        is_partial = bool(requested_num_samples)
        return "tensor_dir", {
            "selected_count": len(paths),
            "expected_count": None,
            "is_partial_validation": is_partial,
            "validation_scope": "partial_smoke" if is_partial else "tensor_dir_all_selected",
            "tensor_dir": str(args.tensor_dir),
            "requested_num_samples": requested_num_samples or None,
        }, paths
    raise ValueError("Provide one data source: --split_manifest, --tensor_dir, or --synthetic_smoke")


def main() -> int:
    args = _parse_args()
    mode = _resolve_mode(args)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    dtype = _resolve_dtype(args.dtype, device)

    source_name, source_meta, paths = _build_eval_source(args)

    cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model_id, config=cfg, torch_dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True).eval().to(device)

    weights_load_report = None
    if args.load_simlingo_weights:
        if not args.simlingo_checkpoint:
            raise ValueError("--load_simlingo_weights requires --simlingo_checkpoint")
        weights_load_report = load_simlingo_vision_weights_into_internvl(
            model, args.simlingo_checkpoint, strict_counts=True, verify_exact=True, map_location="cpu"
        )
        print("SIMLINGO_WEIGHTS_LOADED=" + json.dumps(weights_load_report.to_dict()))
        if not args.weights_tag:
            args.weights_tag = weights_load_report.weights_tag

    vm = model.vision_model
    for p in model.parameters():
        p.requires_grad = False

    embedder = InternViTMultiScalePatchEmbedder(vm.embeddings, supported_patch_sizes=(14, 28, 56)).to(device)
    dense = DenseInternViTReference(vision_model=vm, mlp1=model.mlp1, select_layer=int(getattr(model, "select_layer", -1)),
                                     downsample_ratio=float(getattr(model, "downsample_ratio", 0.5)), ps_version=str(getattr(model, "ps_version", "v2"))).to(device).eval()

    learned = None
    m2_learned = None
    ckpt_meta = None
    if mode == "learned":
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        if not isinstance(ckpt, dict) or "adapter_state_dict" not in ckpt:
            raise ValueError("Invalid checkpoint: missing adapter_state_dict")
        if ckpt.get("adapter_class") not in (None, "Patch28ToMLP1Adapter"):
            raise ValueError(f"Incompatible checkpoint adapter_class={ckpt.get('adapter_class')!r}")
        learned = Patch28ToMLP1Adapter(in_dim=int(getattr(vm.embeddings, "embed_dim", 1024)), out_dim=4096).to(device=device, dtype=dtype)
        learned.load_state_dict(ckpt["adapter_state_dict"], strict=True)
        ckpt_meta = {"epoch": ckpt.get("epoch"), "global_step": ckpt.get("global_step"), "config": ckpt.get("config")}
        learned.eval()
        m2_learned = MultiScaleSplitVision(
            cfg={"vision": {"embed_dim": int(getattr(vm.embeddings, "embed_dim", 1024)), "base_num_tokens": 256},
                 "patchifier": {"use_pretrained_sparse_encoder": True, "use_patch28_mlp1_adapter": True, "pack_variable_length": False,
                                "select_layer": int(getattr(model, "select_layer", -1))}},
            embedder=embedder, vision_model=vm, mlp1=model.mlp1, patch28_mlp1_adapter=learned,
        ).to(device).eval()

    # Repeat×4 baseline evaluated through the same M2 hidden-state path (no learned adapter).
    # We do not instantiate a random learned adapter in repeat_only mode.

    results: Dict[str, Any] = {
        "model_id": args.model_id,
        "mode": mode,
        "device": str(device),
        "dtype": str(dtype),
        "data_source": source_name,
        "source_meta": source_meta,
        "synthetic_smoke": bool(args.synthetic_smoke),
        "checkpoint": args.checkpoint or None,
        "checkpoint_meta": ckpt_meta,
        "weights_tag": args.weights_tag or None,
        "simlingo_checkpoint": args.simlingo_checkpoint or None,
        "simlingo_weights_report": (weights_load_report.to_dict() if weights_load_report else None),
        "preprocessing": {
            "rgb": True,
            "resize": [args.image_size, args.image_size],
            "resize_resampling": "PIL.Image.resize default",
            "dtype": "float32",
            "scale": "divide_by_255",
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "layout": "CHW",
        },
        "samples": [],
    }

    # Grad/freeze check only when learned checkpoint is evaluated.
    grad_nonzero = None
    frozen_ok = all((not p.requires_grad) for p in model.parameters()) and all((not p.requires_grad) for p in dense.parameters())
    if mode == "learned":
        assert learned is not None and m2_learned is not None
        learned.train()
        for p in learned.parameters():
            if p.grad is not None:
                p.grad = None
        # one small batch from source
        if source_name == "synthetic_smoke":
            g = torch.Generator().manual_seed(args.seed)
            x0 = torch.randn(1, 3, args.image_size, args.image_size, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
        else:
            first = paths[0]
            if source_name == "tensor_dir":
                x0 = _load_tensor_file_for_eval(first).unsqueeze(0).to(device=device, dtype=dtype)
            else:
                x0 = _pil_rgb_resize_to_tensor(first, args.image_size, IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0).to(device=device, dtype=dtype)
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
        frozen_ok = frozen_ok and all((not p.requires_grad) for p in model.parameters()) and all((not p.requires_grad) for p in dense.parameters())
        learned.zero_grad(set_to_none=True)
        learned.eval()

    # Build M2 path for hidden-state extraction (repeat baseline uses this; learned uses m2_learned).
    # For repeat-only, we still need M2 sparse-encoder hidden states. Use a temporary adapter instance
    # is avoided by constructing MultiScaleSplitVision without enabling patch28 adapter and calling forward.
    m2_hidden = MultiScaleSplitVision(
        cfg={"vision": {"embed_dim": int(getattr(vm.embeddings, "embed_dim", 1024)), "base_num_tokens": 256},
             "patchifier": {"use_pretrained_sparse_encoder": True, "use_patch28_mlp1_adapter": False, "pack_variable_length": False,
                            "select_layer": int(getattr(model, "select_layer", -1))}},
        embedder=embedder, vision_model=vm, mlp1=model.mlp1,
    ).to(device).eval()

    agg_learned_pre = _acc_init()
    agg_learned_post = _acc_init()
    agg_repeat_pre = _acc_init()
    agg_repeat_post = _acc_init()
    n_samples = 0

    def eval_batch(x: torch.Tensor) -> None:
        nonlocal n_samples
        with torch.inference_mode():
            teacher = dense(x, require_mlp1=True)
            ego = torch.zeros(x.shape[0], 2, device=device, dtype=torch.float32)
            tps = torch.zeros(x.shape[0], 2, 2, device=device, dtype=torch.float32)
            out_hidden = m2_hidden(x, ego, tps, rho=1.0)
            hidden = out_hidden.tokens  # [B,256,1024]
            repeat_pre = hidden.repeat(1, 1, 4)
            repeat_post = model.mlp1(repeat_pre)
            _acc_add(agg_repeat_pre, _cos_stats_sum(repeat_pre, teacher.pixel_shuffled_tokens))
            _acc_add(agg_repeat_post, _cos_stats_sum(repeat_post, teacher.projected_tokens))

            rec: Dict[str, Any] = {
                "batch_size": int(x.shape[0]),
                "repeat_pre_shape": list(repeat_pre.shape),
                "repeat_post_shape": list(repeat_post.shape),
            }
            if mode == "learned":
                assert m2_learned is not None
                out_learned = m2_learned(x, ego, tps, rho=1.0)
                learned_pre = out_learned.aux_timing["patch28_pre_mlp1_tokens"]
                learned_post = out_learned.aux_timing["projected_tokens"]
                _acc_add(agg_learned_pre, _cos_stats_sum(learned_pre, teacher.pixel_shuffled_tokens))
                _acc_add(agg_learned_post, _cos_stats_sum(learned_post, teacher.projected_tokens))
                rec["learned_pre_shape"] = list(learned_pre.shape)
                rec["learned_post_shape"] = list(learned_post.shape)
            results["samples"].append(rec)
            n_samples += int(x.shape[0])

    if source_name == "synthetic_smoke":
        g = torch.Generator().manual_seed(args.seed)
        remaining = max(1, int(args.num_samples))
        bs = max(1, int(args.batch_size))
        while remaining > 0:
            take = min(bs, remaining)
            x = torch.stack([torch.randn(3, args.image_size, args.image_size, generator=g, dtype=torch.float32) for _ in range(take)], dim=0)
            eval_batch(x.to(device=device, dtype=dtype))
            remaining -= take
    else:
        bs = max(1, int(args.batch_size))
        batch: List[torch.Tensor] = []
        for p in paths:
            if source_name == "tensor_dir":
                t = _load_tensor_file_for_eval(p)
            else:
                t = _pil_rgb_resize_to_tensor(p, args.image_size, IMAGENET_MEAN, IMAGENET_STD)
            batch.append(t)
            if len(batch) >= bs:
                eval_batch(torch.stack(batch, dim=0).to(device=device, dtype=dtype))
                batch = []
        if batch:
            eval_batch(torch.stack(batch, dim=0).to(device=device, dtype=dtype))

    summary: Dict[str, Any] = {
        "num_samples": n_samples,
        "expected_count": source_meta.get("expected_count"),
        "selected_count": source_meta.get("selected_count", n_samples),
        "is_partial_validation": bool(source_meta.get("is_partial_validation", False)),
        "validation_scope": source_meta.get("validation_scope"),
        "repeat_pre_vs_teacher": _finalize_stats(agg_repeat_pre),
        "repeat_post_vs_teacher": _finalize_stats(agg_repeat_post),
        "teacher_and_mlp1_frozen": bool(frozen_ok),
    }
    if mode == "learned":
        summary["learned_pre_vs_teacher"] = _finalize_stats(agg_learned_pre)
        summary["learned_post_vs_teacher"] = _finalize_stats(agg_learned_post)
        summary["adapter_param_count"] = sum(p.numel() for p in learned.parameters()) if learned is not None else None
        summary["adapter_grad_nonzero_observed"] = bool(grad_nonzero)
    else:
        summary["adapter_param_count"] = None
        summary["adapter_grad_nonzero_observed"] = None
        summary["note"] = "repeat_only mode: learned adapter was not instantiated or evaluated"

    results["summary"] = summary
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"OUTPUT_JSON={out}")
    print("VALIDATION_SUMMARY=" + json.dumps(summary))
    if args.synthetic_smoke:
        print("RESULT_LABEL=SYNTHETIC_SMOKE_ONLY_NOT_REAL_VALIDATION")
    else:
        print("RESULT_LABEL=REAL_DATA_VALIDATION_RUN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
