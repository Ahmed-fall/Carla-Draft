"""Train M2 Patch-28->MLP1 adapter with POST-MLP1 MSE (feature-space distillation).

Separate from scripts/train_m2_patch28_adapter_kaggle.py (kept unchanged).

Objective (this script):
  loss = pre_cosine_distance(pred_pre, teacher_pre)
       + post_mse_weight * post_mse(pred_post, teacher_post)

Where:
  pred_pre   = out.aux_timing["patch28_pre_mlp1_tokens"]  [B,256,4096]
  teacher_pre= dense(...).pixel_shuffled_tokens            [B,256,4096]
  pred_post  = out.aux_timing["projected_tokens"]          [B,256,896] (after frozen mlp1)
  teacher_post = dense(...).projected_tokens               [B,256,896]

IMPORTANT:
- Trains ONLY the new Patch28ToMLP1Adapter. Vision model and mlp1 are frozen and checked.
- Feature-space distillation only. NOT driving-performance proof.
- No large dataset download. No secrets required.
- Do not start full training unless explicitly intended by operator.

Manifest mode (for controlled experiments):
- --split_manifest JSON with exact train_images/validation_images lists
- --image_root directory containing those image files
- No random re-splitting when manifest is supplied.
- Validates counts/uniqueness/missing files/no overlap before model loading.
- Verifies expected manifest SHA256 unless explicitly overridden (not recommended).

Preprocessing (preserved): RGB, resize 448x448 (PIL default resampling), float32 CHW,
/255, ImageNet mean/std.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset, Subset
except Exception as e:  # pragma: no cover
    raise SystemExit(f"Missing dependency 'torch': {e}")

try:
    from transformers import AutoConfig, AutoModel
except Exception as e:  # pragma: no cover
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


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_save(obj: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_tensor_file(path: Path) -> torch.Tensor:
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, torch.Tensor):
        t = obj
    elif isinstance(obj, dict):
        for k in ("pixel_values", "image", "tensor", "pixel_value"):
            if k in obj and isinstance(obj[k], torch.Tensor):
                t = obj[k]
                break
        else:
            raise ValueError(f"Unsupported tensor dict keys in {path}: {list(obj.keys())[:10]}")
    else:
        raise ValueError(f"Unsupported tensor payload in {path}: {type(obj).__name__}")
    if t.ndim == 4 and t.shape[0] == 1:
        t = t[0]
    if t.ndim != 3 or tuple(t.shape) != (3, 448, 448):
        raise ValueError(f"Expected tensor [3,448,448] (or [1,3,448,448]) in {path}, got {tuple(t.shape)}")
    return t.float().contiguous()


class TensorDirDataset(Dataset):
    def __init__(self, root: Path):
        self.paths = sorted([p for p in root.iterdir() if p.suffix.lower() in {".pt", ".pth"}])
        if not self.paths:
            raise ValueError(f"No .pt/.pth tensors found in {root}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return _load_tensor_file(self.paths[idx])


class ManifestTensorDataset(Dataset):
    def __init__(self, manifest: Path):
        text = manifest.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Empty manifest: {manifest}")
        if manifest.suffix.lower() == ".json":
            obj = json.loads(text)
            if isinstance(obj, dict) and "paths" in obj:
                obj = obj["paths"]
            if not isinstance(obj, list):
                raise ValueError("JSON manifest must be a list or {'paths': [...]} ")
            paths = [Path(str(x)) for x in obj]
        else:
            paths = []
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                if line.startswith("{"):
                    obj = json.loads(line)
                    p = obj.get("path") or obj.get("tensor") or obj.get("file")
                    if not p:
                        raise ValueError(f"Manifest jsonl line missing path field: {line[:120]}")
                    paths.append(Path(str(p)))
                else:
                    paths.append(Path(line))
        self.paths = paths
        if not self.paths:
            raise ValueError(f"No paths found in manifest {manifest}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return _load_tensor_file(self.paths[idx])


def _pil_rgb_resize_to_tensor(path: Path, image_size: int, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    try:
        from PIL import Image  # type: ignore
    except Exception as e:
        raise RuntimeError(f"Pillow is required for image loading: {e}")
    import numpy as np  # local dependency expected in ML env

    img = Image.open(path).convert("RGB").resize((image_size, image_size))
    x = torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1).float() / 255.0
    mean_t = torch.tensor(list(mean), dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(list(std), dtype=torch.float32).view(3, 1, 1)
    x = (x - mean_t) / std_t
    return x.contiguous()


class ImageListDataset(Dataset):
    def __init__(self, paths: Sequence[Path], image_size: int = 448, mean: Sequence[float] = IMAGENET_MEAN, std: Sequence[float] = IMAGENET_STD):
        self.paths = [Path(p) for p in paths]
        if not self.paths:
            raise ValueError("ImageListDataset requires at least one path")
        self.image_size = int(image_size)
        self.mean = tuple(float(x) for x in mean)
        self.std = tuple(float(x) for x in std)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return _pil_rgb_resize_to_tensor(self.paths[idx], self.image_size, self.mean, self.std)


class ImageDirDataset(Dataset):
    def __init__(self, root: Path, image_size: int = 448, mean: Sequence[float] = IMAGENET_MEAN, std: Sequence[float] = IMAGENET_STD):
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.paths = sorted([p for p in root.iterdir() if p.suffix.lower() in exts])
        if not self.paths:
            raise ValueError(f"No images found in {root}")
        self.image_size = int(image_size)
        self.mean = tuple(float(x) for x in mean)
        self.std = tuple(float(x) for x in std)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return _pil_rgb_resize_to_tensor(self.paths[idx], self.image_size, self.mean, self.std)


class SyntheticTensorDataset(Dataset):
    def __init__(self, n: int = 64, seed: int = 42):
        self.n = int(n)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(self.seed + idx)
        return torch.randn(3, 448, 448, generator=g, dtype=torch.float32)


def _collate(batch: List[torch.Tensor]) -> torch.Tensor:
    return torch.stack(batch, dim=0)

def _cosine_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_n = torch.nn.functional.normalize(pred.float(), dim=-1)
    tgt_n = torch.nn.functional.normalize(target.float(), dim=-1)
    return (1.0 - (pred_n * tgt_n).sum(dim=-1)).mean()


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_manifest_image_paths(names: Sequence[Any], image_root: Path, *, field: str) -> List[Path]:
    out: List[Path] = []
    for i, name in enumerate(names):
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{field}[{i}] must be a non-empty string filename")
        p = image_root / name
        out.append(p)
    return out


def load_split_manifest(
    manifest_path: Path,
    image_root: Path,
    *,
    expected_sha256: str = EXPECTED_MANIFEST_SHA256,
    expected_train_count: Optional[int] = 6300,
    expected_val_count: Optional[int] = 700,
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
    if len(train_names) == 0 or len(val_names) == 0:
        raise ValueError("train_images and validation_images must be non-empty")

    train_set = set(train_names)
    val_set = set(val_names)
    if len(train_set) != len(train_names):
        raise ValueError(f"train_images contains duplicates: {len(train_names) - len(train_set)}")
    if len(val_set) != len(val_names):
        raise ValueError(f"validation_images contains duplicates: {len(val_names) - len(val_set)}")
    overlap = train_set & val_set
    if overlap:
        sample = sorted(list(overlap))[:5]
        raise ValueError(f"train/validation overlap detected ({len(overlap)}). sample={sample}")

    if expected_train_count is not None and len(train_names) != int(expected_train_count):
        raise ValueError(f"Expected {expected_train_count} train_images, got {len(train_names)}")
    if expected_val_count is not None and len(val_names) != int(expected_val_count):
        raise ValueError(f"Expected {expected_val_count} validation_images, got {len(val_names)}")

    train_paths = _resolve_manifest_image_paths(train_names, image_root, field="train_images")
    val_paths = _resolve_manifest_image_paths(val_names, image_root, field="validation_images")
    missing = [str(p) for p in (train_paths + val_paths) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} image(s) referenced by manifest. sample={missing[:5]}")

    # Also ensure files are files (not dirs)
    bad = [str(p) for p in (train_paths + val_paths) if not p.is_file()]
    if bad:
        raise ValueError(f"Manifest references non-file paths: sample={bad[:5]}")

    return {
        "manifest_path": str(manifest_path),
        "manifest_sha256": actual_sha256.lower(),
        "manifest_split_type": manifest.get("split_type"),
        "manifest_seed": manifest.get("seed"),
        "train_count": len(train_paths),
        "val_count": len(val_paths),
        "train_paths": train_paths,
        "val_paths": val_paths,
        "manifest": manifest,
    }


def _build_datasets(args: argparse.Namespace) -> Tuple[Dataset, Dataset, str, Dict[str, Any]]:
    meta: Dict[str, Any] = {"data_source": None}
    if args.split_manifest:
        if args.synthetic_smoke or args.tensor_dir or args.tensor_manifest or args.image_dir:
            raise ValueError("When --split_manifest is provided, do not also pass --synthetic_smoke/--tensor_dir/--tensor_manifest/--image_dir")
        if not args.image_root:
            raise ValueError("--image_root is required when --split_manifest is provided")
        split = load_split_manifest(
            Path(args.split_manifest),
            Path(args.image_root),
            expected_sha256=args.expected_manifest_sha256,
            expected_train_count=args.expected_train_count,
            expected_val_count=args.expected_val_count,
            allow_unexpected_sha256=bool(args.allow_unexpected_manifest_sha256),
        )
        train = ImageListDataset(split["train_paths"], image_size=args.image_size)
        val = ImageListDataset(split["val_paths"], image_size=args.image_size)
        meta.update({
            "data_source": "split_manifest_images",
            "split_manifest_path": split["manifest_path"],
            "split_manifest_sha256": split["manifest_sha256"],
            "split_type": split["manifest_split_type"],
            "split_manifest_seed": split["manifest_seed"],
            "train_count": split["train_count"],
            "val_count": split["val_count"],
            "image_root": str(Path(args.image_root)),
        })
        return train, val, "split_manifest_images", meta

    if args.synthetic_smoke:
        n = int(args.synthetic_samples)
        n_train = max(1, int(n * 0.8))
        n_val = max(1, n - n_train)
        ds = SyntheticTensorDataset(n=n_train + n_val, seed=args.seed)
        train = Subset(ds, list(range(0, n_train)))
        val = Subset(ds, list(range(n_train, n_train + n_val)))
        meta.update({"data_source": "synthetic_smoke", "train_count": len(train), "val_count": len(val)})
        return train, val, "synthetic_smoke", meta

    if args.tensor_dir:
        ds = TensorDirDataset(Path(args.tensor_dir))
    elif args.tensor_manifest:
        ds = ManifestTensorDataset(Path(args.tensor_manifest))
    elif args.image_dir:
        ds = ImageDirDataset(Path(args.image_dir), image_size=args.image_size)
    else:
        raise ValueError("Provide one data source: --split_manifest, --tensor_dir, --tensor_manifest, --image_dir, or --synthetic_smoke")
    n = len(ds)
    if n < 2:
        raise ValueError("Need at least 2 samples for train/val split")
    idx = list(range(n))
    rng = random.Random(args.seed)
    rng.shuffle(idx)
    n_val = max(1, int(math.ceil(n * args.val_fraction)))
    n_val = min(n_val, n - 1)
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    train = Subset(ds, train_idx)
    val = Subset(ds, val_idx)
    meta.update({"data_source": "real_local_data", "train_count": len(train), "val_count": len(val)})
    return train, val, "real_local_data", meta

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train M2 Patch-28 adapter with post-MLP1 MSE (feature-space distillation).")
    p.add_argument("--model_id", default=os.environ.get("MODEL_ID", "OpenGVLab/InternVL2-1B"))
    p.add_argument("--simlingo_checkpoint", default="", help="Optional SimLingo checkpoint path (identity/loader input).")
    p.add_argument("--load_simlingo_weights", action="store_true", help="Load SimLingo vision+mlp1 weights into HF model before training (strict).")
    p.add_argument("--device", default=os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--image_size", type=int, default=448)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--post_mse_weight", type=float, default=None, help="REQUIRED. Weight for post-MLP1 MSE term. No automatic calibration is performed.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--max_train_batches", type=int, default=0)
    p.add_argument("--max_val_batches", type=int, default=0)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--resume_from", default="")
    p.add_argument("--overwrite_checkpoint", action="store_true")
    # Data sources
    p.add_argument("--split_manifest", default="", help="JSON manifest with train_images/validation_images lists.")
    p.add_argument("--image_root", default="", help="Root directory containing manifest image filenames.")
    p.add_argument("--expected_manifest_sha256", default=EXPECTED_MANIFEST_SHA256)
    p.add_argument("--allow_unexpected_manifest_sha256", action="store_true", help="NOT recommended; refuses by default.")
    p.add_argument("--expected_train_count", type=int, default=6300)
    p.add_argument("--expected_val_count", type=int, default=700)
    p.add_argument("--tensor_dir", default="")
    p.add_argument("--tensor_manifest", default="")
    p.add_argument("--image_dir", default="")
    p.add_argument("--synthetic_smoke", action="store_true")
    p.add_argument("--synthetic_samples", type=int, default=64)
    # Initialization / identity
    p.add_argument("--init_repeat4", action="store_true", help="Initialize adapter as Repeat×4 baseline (stacked identity, zero bias).")
    p.add_argument("--weights_tag", default="", help="Optional weights identity tag to record (e.g. SimLingo weights tag).")
    return p.parse_args()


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


def _weighted_mean(sum_val: float, count: int) -> float:
    return float(sum_val / max(count, 1))


def main() -> int:
    args = _parse_args()
    if args.post_mse_weight is None:
        raise ValueError("--post_mse_weight is required (no automatic calibration). Provide an explicit value.")
    post_mse_weight = float(args.post_mse_weight)
    if post_mse_weight < 0:
        raise ValueError("--post_mse_weight must be >= 0")
    if args.allow_unexpected_manifest_sha256:
        print("WARNING=ALLOW_UNEXPECTED_MANIFEST_SHA256_ENABLED")

    _set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    dtype = _resolve_dtype(args.dtype, device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "patch28_mlp1_adapter_post_mse.pt"
    if ckpt_path.exists() and not args.overwrite_checkpoint and not args.resume_from:
        raise FileExistsError(f"Checkpoint exists: {ckpt_path} (use --overwrite_checkpoint or --resume_from)")

    # Build/validate dataset BEFORE model loading (manifest checks happen here).
    train_ds, val_ds, data_source, data_meta = _build_datasets(args)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=_collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=_collate)

    print(f"model_id={args.model_id} device={device} dtype={dtype} data_source={data_source} post_mse_weight={post_mse_weight}")
    if data_source == "synthetic_smoke":
        print("WARNING=SYNTHETIC_SMOKE_ONLY_NOT_REAL_TRAINING")

    cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model_id, config=cfg, torch_dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True).eval().to(device)

    weights_load_report = None
    if args.load_simlingo_weights:
        if not args.simlingo_checkpoint:
            raise ValueError("--load_simlingo_weights requires --simlingo_checkpoint")
        weights_load_report = load_simlingo_vision_weights_into_internvl(
            model,
            args.simlingo_checkpoint,
            strict_counts=True,
            verify_exact=True,
            map_location="cpu",
        )
        print("SIMLINGO_WEIGHTS_LOADED=" + json.dumps(weights_load_report.to_dict()))
        if not args.weights_tag:
            args.weights_tag = weights_load_report.weights_tag

    vm = model.vision_model
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    embedder = InternViTMultiScalePatchEmbedder(vm.embeddings, supported_patch_sizes=(14, 28, 56)).to(device)
    dense = DenseInternViTReference(
        vision_model=vm,
        mlp1=model.mlp1,
        select_layer=int(getattr(model, "select_layer", -1)),
        downsample_ratio=float(getattr(model, "downsample_ratio", 0.5)),
        ps_version=str(getattr(model, "ps_version", "v2")),
    ).to(device).eval()
    for p in dense.parameters():
        p.requires_grad = False

    adapter = Patch28ToMLP1Adapter(in_dim=int(getattr(vm.embeddings, "embed_dim", 1024)), out_dim=4096).to(device=device, dtype=dtype)
    init_mode = "default"
    if args.init_repeat4:
        make_repeat_x4_adapter(adapter)
        init_mode = "repeat_x4_identity_stacked_zero_bias"
    adapter.train()

    m2 = MultiScaleSplitVision(
        cfg={"vision": {"embed_dim": int(getattr(vm.embeddings, "embed_dim", 1024)), "base_num_tokens": 256},
             "patchifier": {"use_pretrained_sparse_encoder": True, "use_patch28_mlp1_adapter": True, "pack_variable_length": False,
                            "select_layer": int(getattr(model, "select_layer", -1))}},
        embedder=embedder,
        vision_model=vm,
        mlp1=model.mlp1,
        patch28_mlp1_adapter=adapter,
    ).to(device).eval()
    for n, p in m2.named_parameters():
        p.requires_grad = n.startswith("patch28_mlp1_adapter.")

    trainable = [p for p in m2.parameters() if p.requires_grad]
    frozen_trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if frozen_trainable:
        raise RuntimeError(f"Teacher/model parameters must be frozen; found trainable: {frozen_trainable[:5]}")
    if not trainable:
        raise RuntimeError("No trainable adapter parameters found")
    bad_trainable = [n for n, p in m2.named_parameters() if p.requires_grad and not n.startswith("patch28_mlp1_adapter.")]
    if bad_trainable:
        raise RuntimeError(f"Only patch28_mlp1_adapter parameters may be trainable; got {bad_trainable[:5]}")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    start_epoch = 0
    global_step = 0

    run_config = {
        "script": "train_m2_patch28_adapter_post_mse.py",
        "objective": "pre_cosine_distance_plus_post_mse",
        "post_mse_weight": post_mse_weight,
        "model_id": args.model_id,
        "simlingo_checkpoint": args.simlingo_checkpoint or None,
        "simlingo_checkpoint_sha256": (weights_load_report.checkpoint_sha256 if weights_load_report else None),
        "weights_tag": args.weights_tag or None,
        "init_mode": init_mode,
        "dtype": str(dtype),
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "data_source": data_source,
        "synthetic_smoke": bool(args.synthetic_smoke),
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
        **data_meta,
    }

    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location="cpu")
        if not isinstance(ckpt, dict):
            raise ValueError("Incompatible checkpoint: expected dict payload")
        if ckpt.get("adapter_class") != "Patch28ToMLP1Adapter":
            raise ValueError("Incompatible checkpoint: adapter_class mismatch")
        ckpt_cfg = ckpt.get("config", {})
        if not isinstance(ckpt_cfg, dict):
            raise ValueError("Incompatible checkpoint: missing/invalid config")

        required_present = [
            "model_id", "objective", "post_mse_weight", "init_mode", "image_size", "seed",
            "data_source", "simlingo_checkpoint", "simlingo_checkpoint_sha256", "weights_tag",
        ]
        for k in required_present:
            if k not in ckpt_cfg:
                raise ValueError(f"Incompatible checkpoint: missing required config field '{k}'")

        required_equal = [
            "model_id", "objective", "post_mse_weight", "init_mode", "image_size", "seed",
            "data_source", "simlingo_checkpoint", "simlingo_checkpoint_sha256", "weights_tag",
        ]
        for k in required_equal:
            if ckpt_cfg.get(k) != run_config.get(k):
                raise ValueError(f"Incompatible checkpoint config for {k}: ckpt={ckpt_cfg.get(k)!r} run={run_config.get(k)!r}")

        # Manifest-mode identity must be fully specified on both sides.
        # split_manifest_sha256 is required only for manifest-mode runs (non-manifest runs do not save it).
        if run_config.get("data_source") == "split_manifest_images":
            manifest_required = ["split_manifest_sha256", "split_type", "train_count", "val_count", "split_manifest_path"]
            for k in manifest_required:
                if k not in ckpt_cfg:
                    raise ValueError(f"Incompatible checkpoint: missing required manifest config field '{k}'")
                if k not in run_config:
                    raise ValueError(f"Internal error: current run missing manifest config field '{k}'")
                if ckpt_cfg.get(k) != run_config.get(k):
                    raise ValueError(f"Incompatible checkpoint manifest config for {k}: ckpt={ckpt_cfg.get(k)!r} run={run_config.get(k)!r}")

        # Optimizer/step metadata required for safe resume.
        for k in ["adapter_state_dict", "optimizer_state_dict", "epoch", "global_step"]:
            if k not in ckpt:
                raise ValueError(f"Incompatible checkpoint: missing required field '{k}'")

        adapter.load_state_dict(ckpt["adapter_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        global_step = int(ckpt.get("global_step", 0))
        print(f"RESUMED_FROM={args.resume_from} start_epoch={start_epoch} global_step={global_step}")

    def run_eval() -> Dict[str, Any]:
        adapter.eval()
        total = 0
        sum_loss = 0.0
        sum_cos = 0.0
        sum_mse_pre = 0.0
        sum_mse_post = 0.0
        n_batches = 0
        with torch.inference_mode():
            for bi, batch in enumerate(val_loader):
                if args.max_val_batches and bi >= args.max_val_batches:
                    break
                x = batch.to(device=device, dtype=dtype)
                bs = int(x.shape[0])
                teacher = dense(x, require_mlp1=True)
                ego = torch.zeros(bs, 2, device=device, dtype=torch.float32)
                tps = torch.zeros(bs, 2, 2, device=device, dtype=torch.float32)
                out = m2(x, ego, tps, rho=1.0)
                pred_pre = out.aux_timing["patch28_pre_mlp1_tokens"]
                pred_post = out.aux_timing["projected_tokens"]
                target_pre = teacher.pixel_shuffled_tokens
                target_post = teacher.projected_tokens
                if target_post is None:
                    raise RuntimeError("Teacher projected_tokens missing; require_mlp1=True should produce them")
                if tuple(pred_post.shape) != tuple(target_post.shape):
                    raise ValueError(f"Post-MLP1 shape mismatch: pred={tuple(pred_post.shape)} target={tuple(target_post.shape)}")

                cos_loss = _cosine_distance(pred_pre, target_pre)
                mse_pre = torch.nn.functional.mse_loss(pred_pre.float(), target_pre.float())
                mse_post = torch.nn.functional.mse_loss(pred_post.float(), target_post.float())
                loss = cos_loss + post_mse_weight * mse_post

                sum_loss += float(loss.item()) * bs
                sum_cos += float(cos_loss.item()) * bs
                sum_mse_pre += float(mse_pre.item()) * bs
                sum_mse_post += float(mse_post.item()) * bs
                total += bs
                n_batches += 1
        adapter.train()
        return {
            "loss": _weighted_mean(sum_loss, total),
            "pre_cosine_distance": _weighted_mean(sum_cos, total),
            "pre_mse": _weighted_mean(sum_mse_pre, total),
            "post_mse": _weighted_mean(sum_mse_post, total),
            "batches": n_batches,
            "samples": total,
            "weighted_by": "samples",
        }

    history: List[Dict[str, Any]] = []
    for epoch in range(start_epoch, args.epochs):
        adapter.train()
        for bi, batch in enumerate(train_loader):
            if args.max_train_batches and bi >= args.max_train_batches:
                break
            x = batch.to(device=device, dtype=dtype)
            with torch.no_grad():
                teacher = dense(x, require_mlp1=True)
                target_pre = teacher.pixel_shuffled_tokens
                target_post = teacher.projected_tokens
            if target_post is None:
                raise RuntimeError("Teacher projected_tokens missing")
            ego = torch.zeros(x.shape[0], 2, device=device, dtype=torch.float32)
            tps = torch.zeros(x.shape[0], 2, 2, device=device, dtype=torch.float32)
            out = m2(x, ego, tps, rho=1.0)
            pred_pre = out.aux_timing["patch28_pre_mlp1_tokens"]
            pred_post = out.aux_timing["projected_tokens"]
            if tuple(pred_post.shape) != tuple(target_post.shape):
                raise ValueError(f"Post-MLP1 shape mismatch: pred={tuple(pred_post.shape)} target={tuple(target_post.shape)}")

            cos_loss = _cosine_distance(pred_pre, target_pre)
            mse_pre = torch.nn.functional.mse_loss(pred_pre.float(), target_pre.float())
            mse_post = torch.nn.functional.mse_loss(pred_post.float(), target_post.float())
            loss = cos_loss + post_mse_weight * mse_post

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if any(p.grad is not None for p in model.parameters()):
                raise RuntimeError("Teacher/model received gradients")
            if any(p.grad is not None for p in dense.parameters()):
                raise RuntimeError("Dense reference received gradients")
            optimizer.step()
            global_step += 1
            if global_step % max(args.log_every, 1) == 0:
                print(json.dumps({
                    "epoch": epoch, "step": global_step, "loss": float(loss.item()),
                    "pre_cosine_distance": float(cos_loss.item()), "pre_mse": float(mse_pre.item()),
                    "post_mse": float(mse_post.item()), "post_mse_weight": post_mse_weight,
                    "data_source": data_source,
                }))

        val = run_eval()
        rec = {"epoch": epoch, "global_step": global_step, "val": val, "data_source": data_source}
        history.append(rec)
        print("VAL=" + json.dumps(rec))
        ckpt = {
            "adapter_class": "Patch28ToMLP1Adapter",
            "adapter_state_dict": adapter.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "history": history,
            "config": run_config,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_save(ckpt, ckpt_path)
        (out_dir / "training_history.json").write_text(json.dumps({
            "config": run_config,
            "history": history,
        }, indent=2), encoding="utf-8")

    print("TRAINING_DONE")
    print(f"CHECKPOINT={ckpt_path}")
    if data_source == "synthetic_smoke":
        print("RESULT_LABEL=SYNTHETIC_SMOKE_ONLY_NOT_REAL_TRAINING")
    else:
        print("RESULT_LABEL=REAL_DATA_TRAINING_RUN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
