"""Train M2 Patch-28->MLP1 adapter (feature-space distillation, NOT driving-performance proof).

Target (fixed first-pass):
  Patch-28 hidden states [B,256,1024]
    -> learned Patch28ToMLP1Adapter [B,256,4096]
    -> frozen pretrained mlp1 [B,256,896]

Teacher (frozen):
  DenseInternViTReference / original InternVL2 vision path
    -> pixel_shuffled_tokens [B,256,4096] (primary target)
    -> projected_tokens [B,256,896] (diagnostic)

IMPORTANT:
- Trains ONLY the new adapter. Vision model and mlp1 are frozen and checked.
- Synthetic smoke test is for pipeline sanity only; never reported as real training.
- No large dataset download. No secrets required.

Data options:
- --tensor_dir DIR : directory with *.pt/*.pth files containing tensors shaped [3,448,448] or [1,3,448,448]
- --tensor_manifest FILE : text/jsonl/json list of tensor file paths
- --image_dir DIR : images (*.jpg/*.png/*.jpeg); resized to 448x448 and normalized with configurable mean/std
- --synthetic_smoke : explicit synthetic random tensors (pipeline smoke only)

Example (real data, Kaggle/local):
  python -B scripts/train_m2_patch28_adapter_kaggle.py \
    --tensor_dir /path/to/preprocessed_tiles \
    --output_dir /path/to/out \
    --epochs 1 --batch_size 8 --lr 1e-4

Synthetic smoke only:
  python -B scripts/train_m2_patch28_adapter_kaggle.py --synthetic_smoke --output_dir /tmp/m2_smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _atomic_save(obj: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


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
            # jsonl or plain text lines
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


class ImageDirDataset(Dataset):
    def __init__(self, root: Path, image_size: int = 448, mean: Sequence[float] = (0.485, 0.456, 0.406), std: Sequence[float] = (0.229, 0.224, 0.225)):
        try:
            from PIL import Image  # type: ignore
        except Exception as e:
            raise RuntimeError(f"Pillow is required for --image_dir: {e}")
        self.Image = Image
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.paths = sorted([p for p in root.iterdir() if p.suffix.lower() in exts])
        if not self.paths:
            raise ValueError(f"No images found in {root}")
        self.image_size = int(image_size)
        self.mean = torch.tensor(list(mean), dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(list(std), dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = self.Image.open(self.paths[idx]).convert("RGB").resize((self.image_size, self.image_size))
        # Simple deterministic preprocessing (no torchvision dependency).
        import numpy as np  # local dependency expected in ML env

        x = torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1).float() / 255.0
        x = (x - self.mean) / self.std
        return x.contiguous()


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


def _build_datasets(args: argparse.Namespace) -> tuple[Dataset, Dataset, str]:
    if args.synthetic_smoke:
        n = int(args.synthetic_samples)
        n_train = max(1, int(n * 0.8))
        n_val = max(1, n - n_train)
        ds = SyntheticTensorDataset(n=n_train + n_val, seed=args.seed)
        train = Subset(ds, list(range(0, n_train)))
        val = Subset(ds, list(range(n_train, n_train + n_val)))
        return train, val, "synthetic_smoke"
    if args.tensor_dir:
        ds = TensorDirDataset(Path(args.tensor_dir))
    elif args.tensor_manifest:
        ds = ManifestTensorDataset(Path(args.tensor_manifest))
    elif args.image_dir:
        ds = ImageDirDataset(Path(args.image_dir), image_size=args.image_size)
    else:
        raise ValueError("Provide one data source: --tensor_dir, --tensor_manifest, --image_dir, or --synthetic_smoke")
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
    return Subset(ds, train_idx), Subset(ds, val_idx), "real_local_data"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default=os.environ.get("MODEL_ID", "OpenGVLab/InternVL2-1B"))
    p.add_argument("--device", default=os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--image_size", type=int, default=448)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--mse_weight", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--max_train_batches", type=int, default=0)
    p.add_argument("--max_val_batches", type=int, default=0)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--resume_from", default="")
    p.add_argument("--overwrite_checkpoint", action="store_true")
    p.add_argument("--tensor_dir", default="")
    p.add_argument("--tensor_manifest", default="")
    p.add_argument("--image_dir", default="")
    p.add_argument("--synthetic_smoke", action="store_true")
    p.add_argument("--synthetic_samples", type=int, default=64)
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


def main() -> int:
    args = _parse_args()
    _set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    dtype = _resolve_dtype(args.dtype, device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "patch28_mlp1_adapter.pt"
    if ckpt_path.exists() and not args.overwrite_checkpoint and not args.resume_from:
        raise FileExistsError(f"Checkpoint exists: {ckpt_path} (use --overwrite_checkpoint or --resume_from)")

    train_ds, val_ds, data_source = _build_datasets(args)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=_collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=_collate)

    print(f"model_id={args.model_id} device={device} dtype={dtype} data_source={data_source}")
    if data_source == "synthetic_smoke":
        print("WARNING=SYNTHETIC_SMOKE_ONLY_NOT_REAL_TRAINING")

    cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model_id, config=cfg, torch_dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True).eval().to(device)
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
    adapter.train()
    # Note: adapter dtype matches model dtype for kernel compatibility. For fp32-stability training,
    # use --dtype fp32 or extend this script with explicit autocast/master weights.

    m2 = MultiScaleSplitVision(
        cfg={"vision": {"embed_dim": int(getattr(vm.embeddings, "embed_dim", 1024)), "base_num_tokens": 256},
             "patchifier": {"use_pretrained_sparse_encoder": True, "use_patch28_mlp1_adapter": True, "pack_variable_length": False,
                            "select_layer": int(getattr(model, "select_layer", -1))}},
        embedder=embedder,
        vision_model=vm,
        mlp1=model.mlp1,
        patch28_mlp1_adapter=adapter,
    ).to(device).eval()
    # keep non-adapter modules frozen
    for n, p in m2.named_parameters():
        if n.startswith("patch28_mlp1_adapter."):
            p.requires_grad = True
        else:
            p.requires_grad = False

    trainable = [p for p in m2.parameters() if p.requires_grad]
    frozen_trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if frozen_trainable:
        raise RuntimeError(f"Teacher/model parameters must be frozen; found trainable: {frozen_trainable[:5]}")
    if not trainable:
        raise RuntimeError("No trainable adapter parameters found")
    if any(not n.startswith("patch28_mlp1_adapter.") for n, p in m2.named_parameters() if p.requires_grad):
        raise RuntimeError("Only patch28_mlp1_adapter parameters may be trainable")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    start_epoch = 0
    global_step = 0
    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location="cpu")
        if ckpt.get("adapter_class") != "Patch28ToMLP1Adapter":
            raise ValueError("Incompatible checkpoint: adapter_class mismatch")
        if ckpt.get("config", {}).get("model_id") != args.model_id:
            raise ValueError("Incompatible checkpoint: model_id mismatch")
        adapter.load_state_dict(ckpt["adapter_state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        global_step = int(ckpt.get("global_step", 0))
        print(f"RESUMED_FROM={args.resume_from} start_epoch={start_epoch} global_step={global_step}")

    def run_eval() -> Dict[str, Any]:
        adapter.eval()
        losses = []
        cos_losses = []
        mse_losses = []
        with torch.inference_mode():
            for bi, batch in enumerate(val_loader):
                if args.max_val_batches and bi >= args.max_val_batches:
                    break
                x = batch.to(device=device, dtype=dtype)
                teacher = dense(x, require_mlp1=True)
                ego = torch.zeros(x.shape[0], 2, device=device, dtype=torch.float32)
                tps = torch.zeros(x.shape[0], 2, 2, device=device, dtype=torch.float32)
                out = m2(x, ego, tps, rho=1.0)
                pred = out.aux_timing["patch28_pre_mlp1_tokens"]
                target = teacher.pixel_shuffled_tokens
                cos_loss = _cosine_distance(pred, target)
                mse_loss = torch.nn.functional.mse_loss(pred.float(), target.float())
                loss = cos_loss + float(args.mse_weight) * mse_loss
                losses.append(float(loss.item()))
                cos_losses.append(float(cos_loss.item()))
                mse_losses.append(float(mse_loss.item()))
        adapter.train()
        return {
            "loss": float(sum(losses) / max(len(losses), 1)),
            "cosine_distance": float(sum(cos_losses) / max(len(cos_losses), 1)),
            "mse": float(sum(mse_losses) / max(len(mse_losses), 1)),
            "batches": len(losses),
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
                target = teacher.pixel_shuffled_tokens
            ego = torch.zeros(x.shape[0], 2, device=device, dtype=torch.float32)
            tps = torch.zeros(x.shape[0], 2, 2, device=device, dtype=torch.float32)
            out = m2(x, ego, tps, rho=1.0)
            pred = out.aux_timing["patch28_pre_mlp1_tokens"]
            cos_loss = _cosine_distance(pred, target)
            mse_loss = torch.nn.functional.mse_loss(pred.float(), target.float())
            loss = cos_loss + float(args.mse_weight) * mse_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # safety: ensure no teacher grads
            if any(p.grad is not None for p in model.parameters()):
                raise RuntimeError("Teacher/model received gradients")
            if any(p.grad is not None for p in dense.parameters()):
                raise RuntimeError("Dense reference received gradients")
            optimizer.step()
            global_step += 1
            if global_step % max(args.log_every, 1) == 0:
                print(json.dumps({"epoch": epoch, "step": global_step, "loss": float(loss.item()), "cosine_distance": float(cos_loss.item()), "mse": float(mse_loss.item()), "data_source": data_source}))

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
            "config": {
                "model_id": args.model_id,
                "dtype": str(dtype),
                "image_size": args.image_size,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "mse_weight": args.mse_weight,
                "seed": args.seed,
                "val_fraction": args.val_fraction,
                "data_source": data_source,
                "synthetic_smoke": bool(args.synthetic_smoke),
            },
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_save(ckpt, ckpt_path)
        (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print("TRAINING_DONE")
    print(f"CHECKPOINT={ckpt_path}")
    if data_source == "synthetic_smoke":
        print("RESULT_LABEL=SYNTHETIC_SMOKE_ONLY_NOT_REAL_TRAINING")
    else:
        print("RESULT_LABEL=REAL_DATA_TRAINING_RUN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
