#!/usr/bin/env python3
"""Run real five-frame SimLingo validation on Kaggle.

This deliberately loads the released checkpoint and the pinned M6 frames. It
does not substitute synthetic weights or predictions. The external SimLingo
checkout must already be patched by prepare_simlingo_external.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import torch

from drivesplit.causal.adapters.simlingo_adapter import load_simlingo
from drivesplit.causal.data import Phase0FrameSource, extract_frames

DATASET_REPO = "RenzKa/simlingo"
DATASET_REVISION = "796abab62acaddb6183d0d01c9b43a622c5c58c8"
MODES = ("vanilla", "dense14", "adaptive")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _normalise_manifest(path: Path, out_dir: Path) -> Path:
    """Add archive fields omitted by the compact five-row M6 manifest."""
    rows = _rows(path)
    for row in rows:
        image = row["image_path"].replace("\\", "/")
        shard, member = image.split("/", 1)
        row.setdefault("source_shard", shard)
        row.setdefault("metadata_path", image.replace("/rgb/", "/measurements/").removesuffix(".jpg") + ".json.gz")
        route_parts = member.split("/")
        row.setdefault("scenario", route_parts[4] if len(route_parts) > 4 else "unknown")
    target = out_dir / "manifest_5_validation_normalized.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return target


def _checkpoint_file(root: Path) -> Path:
    candidates = sorted(root.rglob("pytorch_model.pt"))
    if not candidates:
        raise FileNotFoundError(f"No pytorch_model.pt found under {root}")
    return candidates[0]


def _download_shards(manifest: Path, archive_dir: Path) -> list[Path]:
    from huggingface_hub import hf_hub_download

    archive_dir.mkdir(parents=True, exist_ok=True)
    wanted: set[str] = set()
    for row in _rows(manifest):
        shard = row["source_shard"]
        wanted.add(shard)
        if shard.startswith("data_"):
            wanted.add("commentary_" + shard.removeprefix("data_"))
    downloaded = []
    for filename in sorted(wanted):
        target = archive_dir / filename
        if not target.exists():
            cached = hf_hub_download(
                repo_id=DATASET_REPO,
                repo_type="dataset",
                revision=DATASET_REVISION,
                filename=filename,
                local_dir=str(archive_dir),
            )
            target = Path(cached)
        downloaded.append(target)
    return downloaded


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--simlingo-root", type=Path, required=True)
    ap.add_argument("--checkpoint-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--rho", type=float, default=0.70)
    args = ap.parse_args()
    if args.frames != 5:
        raise ValueError("The official validation run is fixed at exactly five frames")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no CPU fallback is permitted")
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor) != (7, 5):
        raise RuntimeError(f"Tesla T4 required, detected {props.name} ({props.major}.{props.minor})")
    os.environ["SIMLINGO_ROOT"] = str(args.simlingo_root.resolve())
    os.environ["PYTORCH_ENABLE_FLASH_SDP"] = "0"
    os.environ["TORCH_SDPA_KERNEL"] = "eager"
    os.environ["DRIVESPLIT_RHO"] = str(args.rho)

    checkpoint = _checkpoint_file(args.checkpoint_root)
    archive_dir = args.repo_root / "data" / "kaggle_archives"
    extracted_dir = args.repo_root / "data" / "kaggle_extracted"
    normalized_manifest = _normalise_manifest(args.manifest, args.repo_root / "data" / "index" / "m6")
    _download_shards(normalized_manifest, archive_dir)
    extraction = extract_frames(normalized_manifest, archive_dir, extracted_dir, include_commentary=True)
    if extraction["missing"]:
        raise RuntimeError(f"Selective M6 extraction missing members: {extraction['missing']}")
    source = Phase0FrameSource(normalized_manifest, extracted_dir, limit=args.frames, require_commentary=True)

    adapter = load_simlingo(
        checkpoint,
        device="cuda",
        dtype=torch.float16,
        hydra_config=args.checkpoint_root / "simlingo" / ".hydra" / "config.yaml",
        pretrained_dir=args.repo_root / "pretrained" / "InternVL2-1B",
        max_new_tokens=100,
        route_as="target_point",
    )
    records: list[dict[str, object]] = []
    for sample in source:
        prep = adapter.prepare(sample)
        for mode in MODES:
            os.environ["DRIVESPLIT_VISION_MODE"] = mode
            generated = adapter.generate(prep)
            gen_stats = dict(getattr(adapter.model.vision_model.image_encoder, "_drivesplit_last_stats", {}))
            teacher = adapter.teacher_force(prep, commentary=sample.commentary)
            tf_stats = dict(getattr(adapter.model.vision_model.image_encoder, "_drivesplit_last_stats", {}))
            records.append({
                "sample_id": sample.frame_id,
                "mode": mode,
                "rho": args.rho if mode == "adaptive" else 1.0,
                "generation_text": generated.text,
                "teacher_forced_text": teacher.text,
                "generation_action": {"q_p": generated.action.q_p.detach().cpu().tolist(), "q_w": generated.action.q_w.detach().cpu().tolist()},
                "teacher_forced_action": {"q_p": teacher.action.q_p.detach().cpu().tolist(), "q_w": teacher.action.q_w.detach().cpu().tolist()},
                "generation_stats": gen_stats,
                "teacher_forced_stats": tf_stats,
            })
    payload = {
        "status": "completed",
        "device": props.name,
        "dtype": "float16",
        "attention": "eager",
        "flash_attention": False,
        "checkpoint": str(checkpoint),
        "manifest": str(args.manifest),
        "frames": args.frames,
        "dataset_revision": DATASET_REVISION,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "records": len(records), "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
