"""Generate matched offline and closed-loop tables from team exports."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .bootstrap import paired_bootstrap
from .visualization import confidence_intervals, overlay, pareto

FRAME_KEYS = ["sample_id", "route_id", "frame_id"]
ROUTE_KEYS = ["route_id", "seed", "evaluation_mode"]
TIMING_FIELDS = ("gpu_name", "hardware_id", "precision", "attention_backend", "batch_size",
                 "torch_version", "cuda_build", "decode_policy", "timing_protocol", "warmup")
# The complete 10K run is the canonical Phase 0 reference. The 100-frame run
# remains available as a smoke-test cohort.
PRIMARY_BASELINE_ID = "aefd3794eff84fd691876be91e36a90e"
PILOT_BASELINE_ID = "98ceb830e4ae41b7945b8237c17be0dd"
BASELINE_ID = PRIMARY_BASELINE_ID
BUDGETS = (0.35, 0.50, 0.70, 0.85)
WAYPOINT_FIELDS = {"route": ("path", 20), "speed_waypoints": ("speed", 10)}


def atomic_json(path, payload):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
        except Exception:
            handle.close()
            temporary.unlink()
            raise
    try:
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load(path):
    if Path(path).suffix == ".jsonl":
        return pd.read_json(path, lines=True, dtype={"sample_id": str, "route_id": str, "frame_id": str})
    return pd.read_csv(path, dtype={"sample_id": str, "route_id": str, "frame_id": str})


def keys(table, columns):
    selected = table.loc[:, columns]
    if selected.isna().any().any() or selected.duplicated().any():
        raise ValueError(f"Expected unique, complete keys {columns}")
    if any(selected[c].astype(str).str.strip().eq("").any() for c in columns):
        raise ValueError(f"Empty value in keys {columns}")
    return pd.MultiIndex.from_frame(selected)


def align(reference, candidate, columns):
    left, right = keys(reference, columns), keys(candidate, columns)
    missing, extra = left.difference(right), right.difference(left)
    if len(missing) or len(extra):
        raise ValueError(f"Cohort mismatch: {len(missing)} missing and {len(extra)} unexpected rows")
    return candidate.iloc[right.get_indexer(left)].reset_index(drop=True)


def trajectory(value, count):
    points = np.asarray(value, dtype=np.float64)
    if points.shape == (1, count, 2):
        points = points[0]
    if points.shape != (count, 2) or not np.isfinite(points).all():
        raise ValueError(f"Expected {count} finite ego-frame xy waypoints in metres")
    return points


def action_drift(reference, candidate):
    reference = reference.reset_index(drop=True)
    candidate = align(reference, candidate, FRAME_KEYS)
    result = reference[FRAME_KEYS].copy()
    for field, (prefix, count) in WAYPOINT_FIELDS.items():
        base = np.stack([trajectory(v, count) for v in reference[field]])
        other = np.stack([trajectory(v, count) for v in candidate[field]])
        distance = np.linalg.norm(other - base, axis=-1)
        result[f"{prefix}_ADE_m"] = distance.mean(axis=1)
        result[f"{prefix}_FDE_m"] = distance[:, -1]
    return result


def measured_signed(table, name):
    vals = pd.to_numeric(table[name], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError(f"Invalid measurements for {name}")
    return vals


def measured(table, name):
    vals = measured_signed(table, name)
    if (vals < 0).any():
        raise ValueError(f"Invalid measurements for {name}")
    return vals


def matched_timing(reference, candidate, manifest_hash, expected, dense, other):
    for field in (*TIMING_FIELDS, "manifest_sha256"):
        if reference.get(field) is None or reference[field] != candidate.get(field):
            raise ValueError(f"Timing metadata missing or mismatched: {field}")
    if reference["manifest_sha256"] != manifest_hash:
        raise ValueError("Timing export uses a different manifest")
    dense = align(expected, dense, FRAME_KEYS)
    other = align(expected, other, FRAME_KEYS)
    dense, other = dense.copy(), other.copy()
    for metric in ("total_ms", "wall_ms"):
        dense[metric], other[metric] = measured(dense, metric), measured(other, metric)
        if (dense[metric] <= 0).any() or (other[metric] <= 0).any():
            raise ValueError(f"Expected positive {metric}")
    paired = [paired_bootstrap(dense, other, m, keys=FRAME_KEYS, cluster="route_id")
              for m in ("total_ms", "wall_ms")]
    return dict(
        gpu_ms=float(other.total_ms.mean()), wall_ms=float(other.wall_ms.mean()),
        wall_fps=float(1000 / other.wall_ms.mean()),
        gpu_p50_ms=float(other.total_ms.quantile(.50)), gpu_p95_ms=float(other.total_ms.quantile(.95)),
        gpu_speedup=float(dense.total_ms.mean() / other.total_ms.mean()),
        gpu_ms_saved=float((dense.total_ms - other.total_ms).mean()),
        patchifier_ms=float(measured(other, "patchifier_ms").mean()) if "patchifier_ms" in other else None,
        peak_allocated_mib=float(measured(other, "peak_allocated_vram_mb").max()) if "peak_allocated_vram_mb" in other else None,
        peak_reserved_mib=float(measured(other, "peak_reserved_vram_mb").max()) if "peak_reserved_vram_mb" in other else None,
        peak_kv_mib=float(measured(other, "kv_cache_bytes").max() / 1024**2) if "kv_cache_bytes" in other else None,
    ), paired


def offline(plan_path, output):
    plan_path, output = Path(plan_path), Path(output)
    plan = json.loads(plan_path.read_text())
    def resolve(name):
        return plan_path.parent / name

    manifest = resolve(plan["manifest"])
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    expected = load(manifest)
    reference = align(expected, load(resolve(plan["vanilla_predictions"])), FRAME_KEYS)
    if not plan["candidates"]:
        raise ValueError("At least one candidate export is required")

    output.mkdir(parents=True, exist_ok=True)
    rows, intervals, timing_runs = [], [], set()
    for candidate in plan["candidates"]:
        run_id = candidate["run_id"]
        if not isinstance(run_id, str) or not run_id or not all(c.isalnum() or c in "_-" for c in run_id):
            raise ValueError("Expected a filename-safe run_id")
        if any(row["run_id"] == run_id for row in rows):
            raise ValueError(f"Duplicate candidate run_id: {run_id}")
        budget = float(candidate["rho_target"])
        if budget not in BUDGETS:
            raise ValueError(f"Unsupported budget: {budget}")

        predictions = align(expected, load(resolve(candidate["predictions"])), FRAME_KEYS)
        if set(predictions["run_id"]) != {run_id}:
            raise ValueError("Prediction run_id does not match the comparison plan")
        count = measured(predictions, "active_visual_tokens")
        if (count < 1).any() or (count % 1 != 0).any() or (count > 512).any():
            raise ValueError("Active visual token count must be an integer in [1, 512]")
        drift = action_drift(reference, predictions)
        drift["rho_actual"] = count / 512
        drift["budget_absolute_error"] = np.abs(drift.rho_actual - budget)
        drift.to_csv(output / f"{run_id}_drift.csv", index=False)
        row = dict(run_id=run_id, model_name=candidate["model_name"], rho_target=budget,
                   frames=len(drift), routes=int(drift.route_id.nunique()),
                   rho_actual=float(drift.rho_actual.mean()),
                   budget_error_pct_points=float(drift.budget_absolute_error.mean() * 100))
        for metric in ("path_ADE_m", "path_FDE_m", "speed_ADE_m", "speed_FDE_m"):
            zero = drift.assign(**{metric: 0.0})
            item = paired_bootstrap(zero, drift, metric, keys=FRAME_KEYS, cluster="route_id")
            row[metric] = item["candidate"]
            intervals.append(dict(item, label=run_id, comparison="drift against saved vanilla"))
        if "CSI" in predictions:
            predictions["CSI"] = measured_signed(predictions, "CSI")
            row["CSI"] = float(predictions.CSI.mean())
            if "CSI" in reference:
                item = paired_bootstrap(reference, predictions, "CSI", keys=FRAME_KEYS,
                                        cluster="route_id", direction="higher")
                intervals.append(dict(item, label=run_id, comparison="paired command sensitivity"))
        if "timing" in candidate:
            protocol = candidate["timing"]
            contract = {field: protocol["candidate_metadata"].get(field) for field in TIMING_FIELDS}
            timing_runs.add(json.dumps(contract, sort_keys=True))
            candidate_frames = load(resolve(protocol["candidate_frames"]))
            if set(candidate_frames["run_id"]) != {run_id}:
                raise ValueError("Timing run_id does not match the candidate")
            timing, timing_intervals = matched_timing(
                protocol["vanilla_metadata"], protocol["candidate_metadata"], digest, expected,
                load(resolve(protocol["vanilla_frames"])), candidate_frames)
            row.update(timing)
            intervals.extend(dict(item, label=run_id, comparison="matched timing") for item in timing_intervals)
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(output / "offline_summary.csv", index=False)
    atomic_json(output / "offline_ci.json", intervals)
    for metric in ("path_ADE_m", "speed_ADE_m", "total_ms", "wall_ms"):
        confidence_intervals(intervals, metric=metric, target=output / f"{metric}_ci")
    for protocol in sorted(timing_runs):
        selected = [c["run_id"] for c in plan["candidates"] if "timing" in c and
                    json.dumps({f: c["timing"]["candidate_metadata"].get(f) for f in TIMING_FIELDS},
                               sort_keys=True) == protocol]
        group = summary[summary.run_id.isin(selected)]
        if len(group) < 2:
            continue
        suffix = hashlib.sha256(protocol.encode()).hexdigest()[:8]
        for cost in ("gpu_ms", "peak_allocated_mib"):
            for metric in ("path_ADE_m", "speed_ADE_m"):
                pareto(group, cost=cost, accuracy=metric, target=output / f"{metric}_{cost}_{suffix}")


def closed_loop(routes_path, reference_path, candidate_path, output):
    routes = Path(routes_path).read_text().splitlines()
    if len(routes) != 44 or len(set(routes)) != 44 or any(not x or x.strip() != x for x in routes):
        raise ValueError("Provide exactly 44 unique route IDs in the official split")
    expected = pd.DataFrame([(route, seed, mode) for route in routes for seed in (42, 43, 44)
                             for mode in ("standard", "latency_injected")], columns=ROUTE_KEYS)
    reference = align(expected, load(reference_path), ROUTE_KEYS)
    candidate = align(expected, load(candidate_path), ROUTE_KEYS)
    results = []
    for mode in ("standard", "latency_injected"):
        left = reference[reference.evaluation_mode == mode]
        right = candidate[candidate.evaluation_mode == mode]
        for metric in ("DS", "SR", "RC", "IS", "PSR", "D50", "Dfeas", "commitment_gap", "CFR",
                       "shortcut_ratio", "wall_ms"):
            if metric not in left or metric not in right:
                continue
            a = pd.to_numeric(left[metric], errors="raise")
            b = pd.to_numeric(right[metric], errors="raise")
            available = np.isfinite(a) & np.isfinite(b)
            if not available.any():
                continue
            pairs = left.loc[available, "route_id"].nunique()
            if pairs < 2:
                results.append(dict(metric=metric, evaluation_mode=mode, pairs=int(available.sum()),
                                    status="insufficient_routes"))
                continue
            report = paired_bootstrap(left, right, metric, keys=ROUTE_KEYS, cluster="route_id",
                                      direction="lower" if metric in {"shortcut_ratio", "wall_ms"} else "higher")
            if metric in {"D50", "Dfeas", "commitment_gap", "CFR"}:
                report["relative_improvement_pct"] = None
                report["relative_improvement_pct_ci95"] = None
            results.append(dict(report, evaluation_mode=mode, label=mode))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "closed_loop_ci.json", results)
    pd.DataFrame(results).to_csv(output / "closed_loop_summary.csv", index=False)
    for metric in ("DS", "SR", "PSR", "commitment_gap"):
        confidence_intervals(results, metric=metric, target=output / f"{metric}_ci")


def patch_overlays(export_path, image_root, output):
    from PIL import Image

    root = Path(image_root).resolve()
    output = Path(output)
    for index, line in enumerate(Path(export_path).read_text().splitlines(), 1):
        record = json.loads(line)
        path = (root / record["image_path"]).resolve()
        if root not in path.parents:
            raise ValueError("Patch image path escapes the image root")
        with Image.open(path) as image:
            if list(image.size) != record["image_size"]:
                raise ValueError("Patch coordinate image size does not match the exported image")
            overlay(image.convert("RGB"), record["decisions"], output / f"hazard_{index:04d}")


def export_m4(frames_path, manifest_path, run_id, output):
    """Export one M4 cell's un-swapped generated actions with M6 frame keys."""
    frame_data = pd.read_parquet(frames_path)
    if frame_data[["method", "seed", "rho_target"]].drop_duplicates().shape[0] != 1:
        raise ValueError("Provide one M4 cell with a single method, seed, and target rho")
    eligible = (frame_data["skip_reason"].isna() & frame_data["commentary_mode"].eq("regen")
                & frame_data["run_command"].eq(frame_data["command"]))
    true = frame_data.loc[eligible, ["frame_id", "q_p", "q_w", "n_tokens_llm"]].copy()
    true = true.rename(columns={"frame_id": "sample_id"})
    present = keys(true, ["sample_id"])
    expected = load(manifest_path)
    index = keys(expected, ["sample_id"])
    if len(index.difference(present)) or len(present.difference(index)):
        raise ValueError("M4 generated actions do not cover the pinned manifest exactly")
    joined = expected[FRAME_KEYS].merge(true, on="sample_id", validate="one_to_one")
    output = Path(output)
    records = []
    for row in joined.to_dict("records"):
        tokens = float(row["n_tokens_llm"])
        if not np.isfinite(tokens) or not 1 <= tokens <= 512 or tokens % 1:
            raise ValueError(f"Invalid LLM token count for {row['sample_id']}")
        records.append(dict(
            run_id=run_id, **{key: row[key] for key in FRAME_KEYS},
            route=trajectory(json.loads(row["q_p"]), 20).tolist(),
            speed_waypoints=trajectory(json.loads(row["q_w"]), 10).tolist(),
            active_visual_tokens=int(tokens),
        ))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        for row in records:
            file.write(json.dumps(row, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    off = modes.add_parser("offline")
    off.add_argument("plan")
    off.add_argument("output")
    loop = modes.add_parser("closed-loop")
    for name in ("routes", "vanilla", "candidate", "output"):
        loop.add_argument(name)
    patch = modes.add_parser("overlays")
    for name in ("export", "image_root", "output"):
        patch.add_argument(name)
    m4 = modes.add_parser("m4-export")
    for name in ("frames_parquet", "manifest", "run_id", "output"):
        m4.add_argument(name)
    args = parser.parse_args()
    if args.mode == "offline":
        offline(args.plan, args.output)
    elif args.mode == "closed-loop":
        closed_loop(args.routes, args.vanilla, args.candidate, args.output)
    elif args.mode == "m4-export":
        export_m4(args.frames_parquet, args.manifest, args.run_id, args.output)
    else:
        patch_overlays(args.export, args.image_root, args.output)


if __name__ == "__main__":
    main()
