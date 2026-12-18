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
import shutil
import tarfile
from pathlib import Path

import torch

from drivesplit.causal.adapters.simlingo_adapter import load_simlingo
from drivesplit.causal.data import Phase0FrameSource, member_paths_for
from drivesplit.offline_data import archive_member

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


def _stream_extract_shards(manifest: Path, out_dir: Path, dataset_root: Path) -> dict[str, object]:
    """Stream only the pinned frame members; never materialize whole shards.

    The M6 extractor is still used for local archives.  Kaggle's disk is too
    small for the multi-GB source tarballs, so the five-frame validation reads
    each public HF tarball in gzip-stream mode and writes only the selected
    RGB, measurement, and commentary members.
    """
    out = Path(out_dir).resolve()
    dataset_root = Path(dataset_root).resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Attached M6 SimLingo dataset is missing: {dataset_root}")
    out.mkdir(parents=True, exist_ok=True)
    wanted_by_shard: dict[str, set[str]] = {}
    for row in _rows(manifest):
        rgb = archive_member(row, "image_path")
        data_shard = row["source_shard"]
        wanted_by_shard.setdefault(data_shard, set()).update(
            (rgb, archive_member(row, "metadata_path"))
        )
        commentary_shard = "commentary_" + data_shard.removeprefix("data_")
        wanted_by_shard.setdefault(commentary_shard, set()).add(
            member_paths_for(rgb)["commentary"]
        )

    extracted = 0
    missing: set[str] = set()
    for shard, wanted in sorted(wanted_by_shard.items()):
        todo = {member for member in wanted if not (out / member).is_file()}
        if not todo:
            continue
        candidates = list(dataset_root.rglob(shard)) + list(dataset_root.rglob(shard + ".bin"))
        if not candidates:
            raise FileNotFoundError(
                f"Required attached M6 archive is missing: {shard}; searched {dataset_root}. "
                "The runner will not download a replacement."
            )
        with candidates[0].open("rb") as archive:
            with tarfile.open(fileobj=archive, mode="r|gz") as tar:
                for info in tar:
                    name = info.name[2:] if info.name.startswith("./") else info.name
                    if name not in todo or not info.isfile():
                        continue
                    target = out / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tar.extractfile(info)
                    if src is None:
                        continue
                    with src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    todo.discard(name)
                    extracted += 1
                    if not todo:
                        break
        missing.update(f"{shard}/{member}" for member in todo)
    missing_list = sorted(missing)
    return {
        "wanted": sum(len(v) for v in wanted_by_shard.values()),
        "extracted": extracted,
        "missing": missing_list,
        "missing_required": [m for m in missing_list if "/commentary/" not in m],
        "missing_optional_commentary": [m for m in missing_list if "/commentary/" in m],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--simlingo-root", type=Path, required=True)
    ap.add_argument("--checkpoint-root", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, required=True,
                    help="Read-only mounted M6 SimLingo dataset; no network fallback")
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
    extracted_dir = args.repo_root / "data" / "kaggle_extracted"
    normalized_manifest = _normalise_manifest(args.manifest, args.repo_root / "data" / "index" / "m6")
    extraction = _stream_extract_shards(normalized_manifest, extracted_dir, args.dataset_root)
    if extraction["missing_required"]:
        raise RuntimeError(f"Selective M6 extraction missing required members: {extraction['missing_required']}")
    if extraction["missing_optional_commentary"]:
        print("WARNING: pinned M6 rows without commentary; using the loader's explicit empty optional field:")
        print(json.dumps(extraction["missing_optional_commentary"], indent=2))
    source = Phase0FrameSource(normalized_manifest, extracted_dir, limit=args.frames, require_commentary=False)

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
