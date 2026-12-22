#!/usr/bin/env python3
"""Generate REAL M2 selection_records for the 40 frozen demo frames (Issue #21).

INFERENCE ONLY. No training/fine-tuning. No checkpoint substitution.

This script uses the actual DriveSPLIT M2 runtime path:
- drivesplit.integration.simlingo_runtime.extract_simlingo_visual_features
  (captures _drivesplit_selection_records per tile with patch_size/row/col/height/width)
- The same runtime config shape as comparison_100.json:
  selection_mode=faithful_budgeted_quadtree, decision_head_arch=split_faithful,
  allow_patch56=False, use_patch28_mixed_scale_adapter=True, base_num_tokens=1024.

IMPORTANT (evidence-based blockers / prerequisites):
- The recovered checkpoint `patch28_mlp1_adapter.pt` (M2_Baseline_Experiment_01, SHA256
  46ef4207...) is a Patch28ToMLP1Adapter baseline checkpoint (feature-space adapter).
  The comparison_100 M2 adaptive runtime path (simlingo_runtime.py) does NOT load that
  checkpoint; it constructs MultiScaleSplitVision with use_patch28_mixed_scale_adapter=True
  and no external patch28 checkpoint. Loading this checkpoint is therefore NOT required for
  reproducing selection_records and would be a substitution unless the target path is changed.
- Genuine M2 comparison-style selection records require the SimLingo/InternVL vision encoder
  weights used by the M2 run (comparison_100 settings record checkpoint_revision
  26c7c89e797d4e25bbf640013317af8da26a5454, simlingo_source_revision
  743b243afd6cf5ff51b9fa1f8cac86f22d569684, OpenGVLab/InternVL2-1B base, T4 fp16 eager).
- This workspace does NOT contain the m6 package (m6.simlingo_adapter/gpu_profiler) used by
  the original M6-M2 reuse notebook, nor SimLingo model weights. Run in Kaggle/environment
  where the model is available.

Inputs:
- --frame-manifest demo/data/selected_frames.json (frozen 40 frames)
- --images-root demo/data/generated/static (contains tiles/*_tile_0.png/*_tile_1.png)
  OR --image-manifest demo/data/generated/image_manifest.json with --images-root
Output:
- JSON with one record per selected frame containing route_id/frame_id/frame_manifest_id,
  mode/rho, vision_stats.selection_records (2 tiles), and provenance.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


def _load_tile(path: Path, image_size: int = 448) -> torch.Tensor:
    # Tiles are already preprocessed 448x448 PNGs in demo/data/generated/static/tiles.
    # We normalize to float tensor [3,H,W] in [0,1] then apply ImageNet norm? NO.
    # The real SimLingo path uses build_transform() (internvl2_utils) which applies
    # ImageNet normalization and resize/crop logic. To avoid guessing, prefer loading
    # the original preprocessed tile as saved and applying the same normalization as
    # SimLingo's build_transform: ToTensor + Normalize(IMAGENET_MEAN/STD).
    img = Image.open(path).convert("RGB")
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), Image.BICUBIC)
    arr = np.asarray(img).astype("float32") / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (x - mean) / std


def _resolve_tiles_for_frame(frame: dict, images_root: Path) -> list[Path]:
    fid = frame["frame_id"]
    safe = fid.replace("/", "__")
    t0 = images_root / "tiles" / f"{safe}_tile_0.png"
    t1 = images_root / "tiles" / f"{safe}_tile_1.png"
    if not t0.exists() or not t1.exists():
        raise FileNotFoundError(f"Missing tiles for {fid}: {t0} / {t1}")
    return [t0, t1]


def _load_model(args):
    # Minimal, evidence-based loader. Requires environment with transformers + model weights.
    # Base model used by M2 validation scripts: OpenGVLab/InternVL2-1B.
    # Comparison_100 provenance: checkpoint_revision 26c7c89e797d4e25bbf640013317af8da26a5454
    # (SimLingo model revision), simlingo_source_revision 743b243afd6cf5ff51b9fa1f8cac86f22d569684.
    from transformers import AutoConfig, AutoModel

    dtype = torch.float16 if args.dtype == "fp16" else (torch.bfloat16 if args.dtype == "bf16" else torch.float32)
    config = AutoConfig.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model_id,
        config=config,
        torch_dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).eval().to(args.device)
    model.img_context_token_id = int(getattr(model, "img_context_token_id", 92546))

    ckpt_report = None
    # Optional: load SimLingo vision+mlp1 weights into InternVL2 model (strict, no download).
    # Use this only with a verified SimLingo checkpoint file.
    if args.simlingo_checkpoint:
        from drivesplit.vision.simlingo_weights import load_simlingo_vision_weights_into_internvl
        ckpt_report = load_simlingo_vision_weights_into_internvl(model, args.simlingo_checkpoint, strict_counts=True)
        report = ckpt_report.to_dict()
        report["expected_checkpoint_revision"] = args.expected_checkpoint_revision
        print("Loaded SimLingo vision/mlp1 weights:", report)
    return model, ckpt_report


class _EncoderWrapper:
    # extract_simlingo_visual_features expects image_encoder.model.{vision_model,mlp1}
    def __init__(self, model):
        self.model = model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame-manifest", default="demo/data/selected_frames.json")
    ap.add_argument("--images-root", default="demo/data/generated/static")
    ap.add_argument("--output", required=True, help="Output JSON path (must not exist unless --overwrite)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--model-id", default=os.environ.get("MODEL_ID", "OpenGVLab/InternVL2-1B"))
    ap.add_argument("--simlingo-checkpoint", default=os.environ.get("SIMLINGO_CHECKPOINT", ""))
    ap.add_argument("--expected-checkpoint-revision", default=os.environ.get("SIMLINGO_CHECKPOINT_REVISION", "26c7c89e797d4e25bbf640013317af8da26a5454"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--mode", default="adaptive")
    ap.add_argument("--rho", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0, help="0 = all 40")
    args = ap.parse_args(argv)

    out = Path(args.output)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite existing output: {out}")

    manifest = json.loads(Path(args.frame_manifest).read_text(encoding="utf-8"))
    frames = manifest["frames"]
    if args.limit > 0:
        frames = frames[: args.limit]

    # Environment matches comparison_100 / runtime expectations.
    os.environ["DRIVESPLIT_VISION_MODE"] = args.mode
    os.environ["DRIVESPLIT_RHO"] = str(args.rho)
    os.environ["DRIVESPLIT_M2_OPTIMIZED"] = "1"
    os.environ["DRIVESPLIT_STAGE_TIMING"] = "1"
    os.environ.setdefault("DRIVESPLIT_M2_OPTIMIZATION", "all")

    model, ckpt_report = _load_model(args)
    image_encoder = _EncoderWrapper(model)

    from drivesplit.integration.simlingo_runtime import extract_simlingo_visual_features

    records = []
    for i, frame in enumerate(frames, 1):
        tile_paths = _resolve_tiles_for_frame(frame, Path(args.images_root))
        tiles = torch.stack([_load_tile(p) for p in tile_paths], dim=0).to(args.device)
        if args.dtype == "fp16":
            tiles = tiles.half()
        elif args.dtype == "bf16":
            tiles = tiles.bfloat16()

        with torch.inference_mode():
            _ = extract_simlingo_visual_features(image_encoder, tiles, mode=args.mode, rho=float(args.rho))

        sel = list(getattr(image_encoder, "_drivesplit_selection_records", []) or [])
        if len(sel) != 2:
            raise RuntimeError(f"{frame['frame_id']}: expected 2 tile selection_records, got {len(sel)}")
        for t in sel:
            for k in ("patch_size", "row", "col", "height", "width"):
                if k not in t:
                    raise RuntimeError(f"{frame['frame_id']}: missing key {k} in selection record")

        rec = {
            "sample_id": frame["frame_id"],
            "frame_manifest_id": frame["frame_id"],
            "route_id": frame["route"],
            "frame_id": frame["frame"],
            "mode": args.mode,
            "rho": float(args.rho),
            "source_rgb_path": frame.get("rgb_path"),
            "vision_stats": {"selection_records": sel},
        }
        records.append(rec)
        print(f"[{i}/{len(frames)}] {frame['frame_id']} tiles={len(sel)}")

    payload = {
        "schema_version": 1,
        "issue": "21",
        "purpose": "real_m2_selection_records_for_frozen_40_frames",
        "settings": {
            "mode": args.mode,
            "rho": float(args.rho),
            "frame_count": len(records),
            "model_id": args.model_id,
            "simlingo_checkpoint": args.simlingo_checkpoint or None,
            "simlingo_checkpoint_sha256": (ckpt_report.checkpoint_sha256 if ckpt_report else None),
            "simlingo_checkpoint_weights_tag": (ckpt_report.weights_tag if ckpt_report else None),
            "expected_checkpoint_revision": args.expected_checkpoint_revision,
            "dtype": args.dtype,
            "m2_optimized_inference": True,
            "stage_timing": True,
            "checkpoint_revision_reference": "26c7c89e797d4e25bbf640013317af8da26a5454",
            "simlingo_source_revision_reference": "743b243afd6cf5ff51b9fa1f8cac86f22d569684",
        },
        "records": {"adaptive:{rho}".format(rho=args.rho): records},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} records to {out}")


if __name__ == "__main__":
    main()
