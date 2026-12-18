#!/usr/bin/env python3
"""Build the M2 comparison notebook from the completed M6 notebook source."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/experimental/DriveSPLIT-M6-M2-Reuse-Kaggle.ipynb"


EXTRACTION_CELL = r'''import csv
import gzip
import hashlib
import json
import shutil
import tarfile
from collections import defaultdict
from pathlib import PurePosixPath
from time import perf_counter
from m6.download_dataset import shard_name, check_disk

def extract_mounted(archive, shard, members, data_root):
    pending = set(members)
    with gzip.open(archive, "rb") as decompressed:
        with tarfile.open(fileobj=decompressed, mode="r|") as tar:
            for member in tar:
                relative = PurePosixPath(member.name)
                if relative not in pending or not member.isfile():
                    continue
                target = data_root / shard / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                check_disk(data_root, member.size)
                temporary = target.with_name(target.name + ".partial")
                with tar.extractfile(member) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output)
                if temporary.stat().st_size != member.size:
                    raise IOError(f"Truncated member: {relative}")
                temporary.replace(target)
                pending.remove(relative)
                if not pending:
                    break
    if pending:
        raise FileNotFoundError(f"{shard} is missing {len(pending)} members: {sorted(pending)[:3]}")

with MANIFEST.open(newline="") as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == len({row["sample_id"] for row in rows}) == 10_000

with (M6_DATASET_ROOT / "source_inventory.json").open() as handle:
    inventory = json.load(handle)
assert inventory["revision"] == "796abab62acaddb6183d0d01c9b43a622c5c58c8"
assert hashlib.sha256((M6_DATASET_ROOT / "manifest_10000.csv").read_bytes()).hexdigest() == inventory["manifest_sha256"]
assert hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == inventory["manifest_sha256"]

by_shard = defaultdict(set)
for row in rows:
    shard = row["source_shard"]
    for column in ("image_path", "metadata_path"):
        path = PurePosixPath(row[column])
        if path.is_absolute() or ".." in path.parts or len(path.parts) < 2 or path.parts[0] != shard:
            raise ValueError(f"Unexpected manifest path: {path}")
        by_shard[shard].add(PurePosixPath(*path.parts[1:]))

transfer_log = {}
for shard, members in sorted(by_shard.items()):
    candidates = list(M6_DATASET_ROOT.rglob(shard)) + list(M6_DATASET_ROOT.rglob(shard + ".bin"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one mounted archive for {shard}, found {candidates}")
    target_root = DATA / shard
    missing = {path for path in members if not (target_root / path).is_file()}
    print(f"{shard}: {len(missing)} mounted members to extract", flush=True)
    started = perf_counter()
    if missing:
        extract_mounted(candidates[0], shard, missing, DATA)
    transfer_log[shard] = {"selected_files": len(members), "files_extracted": len(missing),
                           "extraction_seconds": perf_counter() - started,
                           "archive": candidates[0].name, "source": "attached Kaggle dataset"}
(REPORTS / "data_preparation_10000.json").write_text(json.dumps(transfer_log, indent=2))
assert all((DATA / row[column]).is_file() for row in rows for column in ("image_path", "metadata_path"))
print(f"{len(rows):,} frames ready from the attached SimLingo data dataset.")
'''


COMPARISON_CELL = r'''import csv
import json
import os
import zipfile
from collections import defaultdict

import numpy as np
import torch

from m6.dataloader import make_loader
from m6.dataset import SimLingoDataset
from m6.gpu_profiler import profile_one
from m6.simlingo_adapter import SimLingo

M2_RESULTS = RESULTS / "m2_comparison"
M2_RESULTS.mkdir(parents=True, exist_ok=True)
BUDGETS = (1.0, 0.85, 0.70, 0.50, 0.35)

def selected_ids(limit):
    dataset = SimLingoDataset(DATA, MANIFEST, split="train")
    loader = make_loader(dataset, limit=limit, workers=0, seed=42, batch_size=1)
    subset = loader.dataset
    return [dataset.rows[index]["sample_id"] for index in subset.indices]

def encoder_stats(adapter):
    encoder = adapter.model.vision_model.image_encoder
    return dict(getattr(encoder, "_drivesplit_last_stats", {}))

def run_mode(mode, rho, limit, warmup, optimized=True, optimization_mode="all"):
    dataset = SimLingoDataset(DATA, MANIFEST, split="train")
    loader = make_loader(dataset, limit=limit, workers=0, seed=42, batch_size=1)
    expected = selected_ids(limit)
    os.environ["DRIVESPLIT_VISION_MODE"] = mode
    os.environ["DRIVESPLIT_RHO"] = str(rho)
    os.environ["DRIVESPLIT_M2_OPTIMIZED"] = "1" if optimized else "0"
    os.environ["DRIVESPLIT_M2_OPTIMIZATION"] = optimization_mode
    os.environ["DRIVESPLIT_STAGE_TIMING"] = "1"
    adapter = SimLingo("cuda:0", "float16")
    first = next(iter(loader))[0]
    with torch.inference_mode(), torch.cuda.device(adapter.device):
        prepared, _ = adapter.prepare(first)
        gpu_input = adapter.transfer(prepared)
        for _ in range(warmup):
            adapter.run(gpu_input)
        torch.cuda.synchronize(adapter.device)
    records = []
    for samples in loader:
        sample = samples[0]
        metric, prediction = profile_one(adapter, sample, 0.0)
        stats = encoder_stats(adapter)
        record = {"sample_id": sample["metadata"]["sample_id"], "route_id": sample["metadata"]["route_id"],
                  "frame_id": sample["metadata"]["frame_id"], "mode": mode, "rho": rho,
                  "prediction": prediction, "metrics": metric, "vision_stats": stats}
        records.append(record)
        if len(records) % 10 == 0:
            print(f"{mode} rho={rho} measured {len(records)}/{limit}", flush=True)
    observed = [record["sample_id"] for record in records]
    if observed != expected:
        raise RuntimeError(f"Frame pairing changed for {mode} rho={rho}")
    return records

def trajectory(value):
    array = np.asarray(value, dtype=float)
    if array.ndim == 3:
        array = array[0]
    if array.ndim != 2 or array.shape[1] != 2:
        return None
    return array

def drift(candidate, baseline, field):
    left, right = trajectory(candidate.get(field)), trajectory(baseline.get(field))
    if left is None or right is None or left.shape != right.shape:
        return {"ADE": None, "FDE": None}
    distances = np.linalg.norm(left - right, axis=1)
    return {"ADE": float(distances.mean()), "FDE": float(distances[-1])}

def summary(records, baseline_by_id=None):
    metric_keys = ("patchifier_ms", "vision_ms", "prefill_ms", "decode_ms", "total_ms", "wall_ms")
    values = {}
    for key in metric_keys:
        numbers = [r["vision_stats"].get(key) if key == "patchifier_ms" else r["metrics"].get(key)
                   for r in records]
        numbers = [float(x) for x in numbers if x is not None]
        values[key] = float(np.mean(numbers)) if numbers else None
    values["fps"] = 1000.0 / values["wall_ms"] if values["wall_ms"] else None
    values["peak_allocated_vram_mb"] = max(float(r["metrics"]["peak_allocated_vram_mb"]) for r in records)
    values["peak_reserved_vram_mb"] = max(float(r["metrics"]["peak_reserved_vram_mb"]) for r in records)
    for timing_kind in ("stage_cpu_ms", "stage_gpu_ms"):
        names = sorted({name for r in records for name in r["vision_stats"].get(timing_kind, {})})
        values[timing_kind] = {
            name: float(np.mean([float(r["vision_stats"][timing_kind][name]) for r in records
                                 if name in r["vision_stats"].get(timing_kind, {})]))
            for name in names
        }
    token_stats = [r["vision_stats"] for r in records if r["vision_stats"]]
    values["vit_tokens_per_tile"] = sorted({int(n) for s in token_stats for n in s.get("pre_vit_spatial_per_tile", [])})
    values["llm_image_tokens"] = sorted({int(n) for s in token_stats for n in s.get("visual_tokens_per_sample", [])})
    if baseline_by_id is not None:
        path = [drift(r["prediction"], baseline_by_id[r["sample_id"]]["prediction"], "route") for r in records]
        speed = [drift(r["prediction"], baseline_by_id[r["sample_id"]]["prediction"], "speed_waypoints") for r in records]
        for name, rows in (("path", path), ("speed", speed)):
            for metric in ("ADE", "FDE"):
                numbers = [r[metric] for r in rows if r[metric] is not None]
                values[f"{name}_{metric}_vs_vanilla"] = float(np.mean(numbers)) if numbers else None
    return values

def save(name, payload):
    (M2_RESULTS / name).write_text(json.dumps(payload, indent=2, allow_nan=False))

smoke = {}
for mode, rho in (("vanilla", 1.0), ("dense14", 1.0), ("adaptive", 0.70)):
    smoke[f"{mode}:{rho}"] = run_mode(mode, rho, limit=5, warmup=2, optimized=True)
save("smoke_5.json", smoke)

# A small reference-vs-optimized ablation uses the same five frames and seed.
# The reference path is retained only as an implementation timing control; all
# 100-frame results below use the optimized path.
reference_smoke = run_mode("adaptive", 0.70, limit=5, warmup=2, optimized=False)
optimized_smoke = run_mode("adaptive", 0.70, limit=5, warmup=2, optimized=True)
independent_smoke = {
    optimization_mode: run_mode("adaptive", 0.70, limit=5, warmup=2, optimized=True,
                                optimization_mode=optimization_mode)
    for optimization_mode in ("embedding", "selection", "positional", "projection")
}
save("optimization_ablation_5.json", {
    "settings": {"seed": 42, "frames": 5, "warmup": 2, "rho": 0.70},
    "reference": {"records": reference_smoke, "summary": summary(reference_smoke)},
    "optimized": {"records": optimized_smoke, "summary": summary(optimized_smoke)},
    "independent": {name: {"records": records, "summary": summary(records)}
                    for name, records in independent_smoke.items()},
})
print("Five-frame smoke and optimization ablation passed.")

vanilla = run_mode("vanilla", 1.0, limit=100, warmup=20, optimized=True)
baseline = {r["sample_id"]: r for r in vanilla}
all_records = {"vanilla:1.0": vanilla}
for mode, rho in (("dense14", 1.0), *(("adaptive", value) for value in BUDGETS)):
    all_records[f"{mode}:{rho}"] = run_mode(mode, rho, limit=100, warmup=20, optimized=True)
    save("partial_100.json", all_records)

summaries = {key: summary(records, None if key == "vanilla:1.0" else baseline)
             for key, records in all_records.items()}
payload = {"settings": {"seed": 42, "frames": 100, "warmup": 20, "batch_size": 1,
                         "device": torch.cuda.get_device_name(0), "precision": "float16",
                         "attention": "eager", "flash_attention": False,
                         "m2_optimized_inference": True, "stage_timing": True,
                         "checkpoint_revision": "26c7c89e797d4e25bbf640013317af8da26a5454",
                         "simlingo_source_revision": "743b243afd6cf5ff51b9fa1f8cac86f22d569684"},
          "summaries": summaries, "records": all_records}
save("comparison_100.json", payload)
from scripts.analyze_m2_optimization_results import analyze
from scripts.export_m2_selection_overlays import export as export_selection_overlays

label_map = {}
labels_path = RESULTS / "manifest_10000_trajectories.jsonl"
if labels_path.is_file():
    with labels_path.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            label_map[str(item["sample_id"])] = item["speed_waypoints_xy_m"]
if label_map:
    save("optimization_statistics.json", analyze(payload, label_map))
try:
    export_selection_overlays(payload, M2_RESULTS / "selection_overlays", samples_per_budget=1)
except RuntimeError as exc:
    # Older source runs may not have emitted selection coordinates.  Keep the
    # benchmark valid but make the missing deliverable explicit in the log.
    (M2_RESULTS / "selection_overlays_status.json").write_text(
        json.dumps({"status": "unavailable", "reason": str(exc)}, indent=2)
    )
with zipfile.ZipFile(Path("/kaggle/working/DriveSPLIT-M6-M2-comparison-results.zip"), "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(M2_RESULTS.rglob("*")):
        if path.is_file():
            archive.write(path, path.relative_to(ROOT))
print("Saved /kaggle/working/DriveSPLIT-M6-M2-comparison-results.zip")
'''


def text(cell) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def set_text(cell, value: str) -> None:
    cell["source"] = value


def code_cell(cell_id: str, source: str) -> dict:
    return {"id": cell_id, "cell_type": "code", "source": source, "metadata": {},
            "outputs": [], "execution_count": None}


def markdown_cell(cell_id: str, source: str) -> dict:
    return {"id": cell_id, "cell_type": "markdown", "source": source, "metadata": {}}


def main() -> int:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    by_id = {cell.get("id"): cell for cell in cells}
    set_text(by_id["m6-10000-01"], """# DriveSPLIT M6 infrastructure reused for M2 comparison\n\nThis notebook is based on the completed `clara-10000-frame` notebook. It keeps the original M6 bundle, DataLoader, selective extraction, SimLingo adapter, CUDA profiler and FP16/eager environment. It first runs a five-frame smoke test, then evaluates the same seed-42 100-frame cohort with vanilla, dense-14 and M2 adaptive modes. The completed 10,000-frame vanilla output remains a separate baseline artifact and is not rerun here.\n\nAttach `amr120230247/clara-10000`, `amr120230247/drivesplit-m6-simlingo-10k-shards`, and `amr120230247/drivesplit-experimental-kaggle-final`.\n""")
    cell1 = text(by_id["m6-10000-02"])
    marker = "os.environ['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(ROOT / 'upstream'), os.environ.get('PYTHONPATH', '')])"
    addition = marker + "\n\n# Source-only M2 integration package; Kaggle may expose it as directories or ZIP files.\nPACKAGE_INPUT = next(p.parent for p in Path('/kaggle/input').rglob('PACKAGE_METADATA.json') if 'drivesplit-experimental-kaggle-final' in p.parts)\nPACKAGE_ROOT = PACKAGE_INPUT if (PACKAGE_INPUT / 'scripts').is_dir() else SCRATCH / 'experimental_source'\nPACKAGE_ROOT.mkdir(parents=True, exist_ok=True)\nif PACKAGE_ROOT != PACKAGE_INPUT:\n    for archive_name in ('drivesplit.zip', 'scripts.zip', 'configs.zip', 'data.zip', 'docs.zip', 'tests.zip', 'notebooks.zip'):\n        for archive_path in PACKAGE_INPUT.rglob(archive_name):\n            with zipfile.ZipFile(archive_path) as source:\n                source.extractall(PACKAGE_ROOT)\nPREPARE_SCRIPT = next(PACKAGE_ROOT.rglob('prepare_simlingo_external.py'), None)\nif PREPARE_SCRIPT is None:\n    raise FileNotFoundError(f'Experimental package is missing prepare_simlingo_external.py under {PACKAGE_ROOT}')\npackage_roots = list(PACKAGE_ROOT.rglob('drivesplit/__init__.py'))\nEXPERIMENTAL_SOURCE = package_roots[0].parent.parent if package_roots else PACKAGE_ROOT\nM6_DATASET_ROOT = next(p.parent for p in Path('/kaggle/input').rglob('source_inventory.json') if 'drivesplit-m6-simlingo-10k-shards' in p.parts)\nsys.path.insert(0, str(EXPERIMENTAL_SOURCE))\nos.environ['PYTHONPATH'] = os.pathsep.join([str(EXPERIMENTAL_SOURCE), str(ROOT), str(ROOT / 'upstream'), os.environ.get('PYTHONPATH', '')])\nprint('M2 source:', EXPERIMENTAL_SOURCE)\nprint('M2 preparation script:', PREPARE_SCRIPT)\nprint('M6 mounted data:', M6_DATASET_ROOT)"
    if marker not in cell1:
        raise SystemExit("M6 setup marker not found")
    set_text(by_id["m6-10000-02"], cell1.replace(marker, addition))
    # Both attached datasets contain a manifest copy. Prefer the exact Clara
    # benchmark input when the original loader searches the mounted inputs.
    load_marker = "            candidates = list(input_root.rglob(name))"
    load_replacement = "            candidates = [path for path in input_root.rglob(name) if 'clara-10000' in path.parts] or list(input_root.rglob(name))"
    cell1 = text(by_id["m6-10000-02"])
    if load_marker in cell1:
        cell1 = cell1.replace(load_marker, load_replacement)
    elif load_replacement not in cell1:
        raise SystemExit("manifest discovery marker not found")
    set_text(by_id["m6-10000-02"], cell1)
    cell3 = text(by_id["m6-10000-04"])
    needle = "py('-m', 'm6.setup_upstream', ROOT / 'upstream')"
    replacement = needle + "\npy(str(PREPARE_SCRIPT), '--simlingo-root', ROOT / 'upstream', '--skip-checkpoint')"
    if needle not in cell3:
        raise SystemExit("upstream setup marker not found")
    set_text(by_id["m6-10000-04"], cell3.replace(needle, replacement))
    set_text(by_id["m6-10000-06"], EXTRACTION_CELL)
    prefix = cells[:6]
    suffix = [markdown_cell("m2-comparison-heading", "## Five-frame smoke test and matched 100-frame M2 comparison\n\nVanilla is rerun with the original M6 settings on the same deterministic cohort. M2 modes use the pinned external SimLingo hook and the mounted shard archives. LLM image-token counts remain at the projection contract when required; pre-ViT counts are reported separately.")]
    suffix.append(code_cell("m2-comparison", COMPARISON_CELL))
    notebook["cells"] = prefix + suffix
    notebook["metadata"].setdefault("language_info", {})["version"] = "3.13"
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    # Keep the package's public notebook name synchronized with the working
    # reuse notebook; the former must not remain the old preparation-only file.
    package_notebook = ROOT / "notebooks/experimental/DriveSPLIT-M2-Adaptive-Kaggle.ipynb"
    package_notebook.write_text(NOTEBOOK.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Wrote {NOTEBOOK}")
    print(f"Wrote {package_notebook}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
