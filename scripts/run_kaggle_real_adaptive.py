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
import math
import os
import shutil
import tarfile
import traceback
from pathlib import Path

import torch

from drivesplit.causal.adapters.simlingo_adapter import load_simlingo
from drivesplit.causal.data import Phase0FrameSource, member_paths_for
from drivesplit.offline_data import archive_member

DATASET_REPO = "RenzKa/simlingo"
DATASET_REVISION = "796abab62acaddb6183d0d01c9b43a622c5c58c8"
MODES = ("vanilla", "dense14", "adaptive")


def assess_records(records: list[dict[str, object]], frames: int, budgets: list[float]) -> dict[str, object]:
    """Require real inference and pre-ViT reduction; report LLM reduction separately."""
    stages = ["prepared"]
    failures: list[str] = []
    by_key = {(r["sample_id"], r["mode"], float(r["rho"])): r for r in records}
    sample_ids = sorted({r["sample_id"] for r in records})
    if len(sample_ids) != frames or any((sid, "vanilla", 1.0) not in by_key for sid in sample_ids):
        failures.append("vanilla inference did not finish for every selected frame")
    else:
        stages.append("vanilla_passed")

    dense_errors: list[float] = []
    dense_complete = "vanilla_passed" in stages
    for sid in sample_ids:
        vanilla = by_key.get((sid, "vanilla", 1.0))
        dense = by_key.get((sid, "dense14", 1.0))
        if vanilla is None or dense is None:
            dense_complete = False
            continue
        for key in ("generation_action", "teacher_forced_action"):
            for axis in ("q_p", "q_w"):
                dense_errors.extend(
                    abs(float(a) - float(b))
                    for va, da in zip(vanilla[key][axis], dense[key][axis])
                    for a, b in zip(va, da)
                )
        if (vanilla["generation_text"] != dense["generation_text"] or
                vanilla["teacher_forced_text"] != dense["teacher_forced_text"]):
            dense_complete = False
    max_dense_error = max(dense_errors, default=math.inf)
    if dense_complete and max_dense_error == 0.0:
        stages.append("dense14_passed")
    else:
        failures.append(f"dense-14 did not exactly reproduce vanilla output; maximum action error={max_dense_error}")

    adaptive = [by_key.get((sid, "adaptive", float(rho))) for sid in sample_ids for rho in budgets]
    pre_vit_reduction_observed: bool | None = None
    llm_reduction_observed: bool | None = None
    if len(adaptive) != frames * len(budgets) or any(r is None for r in adaptive):
        failures.append("adaptive inference did not finish for all frames and budgets")
    else:
        adaptive_failures: list[str] = []
        for r in adaptive:
            for key in ("generation_stats", "teacher_forced_stats"):
                stats = r[key]
                counts = stats.get("visual_tokens_per_sample", [])
                after = stats.get("placeholder_tokens_after", [])
                masks = stats.get("attention_mask_lengths", [])
                positions = stats.get("position_id_lengths", [])
                if counts != after or masks != positions or not counts:
                    adaptive_failures.append(f"image-token alignment failed for {r['sample_id']} rho={r['rho']} {key}")
        compressed = [r for r in adaptive if float(r["rho"]) < 1.0]
        pre_vit_reduction_observed = bool(compressed) and all(
            all(int(n) < 1024 for n in r["generation_stats"].get("pre_vit_spatial_per_tile", []))
            and r["generation_stats"].get("pre_vit_spatial_per_tile") for r in compressed
        )
        if not pre_vit_reduction_observed:
            adaptive_failures.append("actual pre-ViT token reduction was not observed at every compressed budget")
        llm_reduction_observed = bool(compressed) and all(
            int(r["generation_stats"].get("visual_tokens_total", 512)) < 512 and
            all(int(n) < int(before) for n, before in zip(
                r["generation_stats"].get("placeholder_tokens_after", []),
                r["generation_stats"].get("placeholder_tokens_before", [])))
            for r in compressed
        )
        if adaptive_failures:
            failures.extend(adaptive_failures)
        else:
            stages.append("adaptive_passed")

    if not failures:
        stages.append("validation_completed")
    return {"status": "validation_completed" if not failures else "validation_failed",
            "completed_stages": stages, "failed_gates": sorted(set(failures)),
            "max_dense_action_abs_error": max_dense_error if math.isfinite(max_dense_error) else None,
            "dense_action_tolerance": 0.0,
            "pre_vit_token_reduction_observed": pre_vit_reduction_observed,
            "llm_image_token_reduction_observed": llm_reduction_observed,
            "expected_budgets": budgets}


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

    The read-only Kaggle mount holds gzip tar archives with .bin suffixes.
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


def _profile(fn, encoder):
    encoder._drivesplit_last_stats = {}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    result = fn()
    end.record()
    end.synchronize()
    stats = dict(encoder._drivesplit_last_stats)
    stats.update(cuda_ms=start.elapsed_time(end), peak_allocated_bytes=torch.cuda.max_memory_allocated())
    return result, stats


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

    torch.manual_seed(42)
    torch.backends.cuda.enable_flash_sdp(False)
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
    encoder = adapter.model.vision_model.image_encoder
    print("Loaded SimLingo", checkpoint, "extraction", extraction, flush=True)
    import yaml
    config = yaml.safe_load((args.repo_root / "configs/experimental/m2_m3_adaptive.yaml").read_text())
    budgets = list(dict.fromkeys([args.rho, *config["vision"]["rho_eval_grid"]]))
    runs = [("vanilla", 1.0), ("dense14", 1.0)] + [("adaptive", r) for r in budgets]
    for sample in source:
        prep = adapter.prepare(sample)
        for mode, rho in runs:
            os.environ["DRIVESPLIT_VISION_MODE"] = mode
            os.environ["DRIVESPLIT_RHO"] = str(rho)
            generated, gen_stats = _profile(lambda: adapter.generate(prep), encoder)
            has_ref = bool(sample.commentary.strip())
            kwargs = {"commentary": sample.commentary} if has_ref else {"token_ids": generated.token_ids}
            teacher, tf_stats = _profile(lambda: adapter.teacher_force(prep, **kwargs), encoder)
            records.append({
                "sample_id": sample.frame_id,
                "mode": mode,
                "rho": rho,
                "reference_available": has_ref,
                "teacher_source": "reference" if has_ref else "self_reinjection",
                "generation_text": generated.text,
                "teacher_forced_text": teacher.text,
                "generation_action": {"q_p": generated.action.q_p.tolist(), "q_w": generated.action.q_w.tolist()},
                "teacher_forced_action": {"q_p": teacher.action.q_p.tolist(), "q_w": teacher.action.q_w.tolist()},
                "generation_stats": gen_stats,
                "teacher_forced_stats": tf_stats,
            })
            print(sample.frame_id, mode, rho, gen_stats, flush=True)
            args.output.with_suffix(".partial.json").write_text(json.dumps(records, allow_nan=False))
    assessment = assess_records(records, args.frames, budgets)
    payload = {
        "extraction": extraction,
        "splitter_trained": False,
        **assessment,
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
    print(json.dumps({"status": payload["status"], "stages": payload["completed_stages"],
                      "failed_gates": payload["failed_gates"], "records": len(records),
                      "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        argv = __import__("sys").argv
        if "--output" in argv:
            target = Path(argv[argv.index("--output") + 1])
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".partial.json")
            target.write_text(json.dumps({
                "status": "validation_failed", "completed_stages": ["prepared"],
                "traceback": traceback.format_exc(),
                "records": json.loads(partial.read_text()) if partial.is_file() else [],
            }, indent=2) + "\n", encoding="utf-8")
        raise
