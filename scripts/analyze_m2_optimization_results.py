#!/usr/bin/env python3
"""Compute percentile, ground-truth, and paired bootstrap statistics offline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _trajectory(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2 or array.shape[1] != 2 or not np.isfinite(array).all():
        return None
    return array


def _error(prediction: Any, truth: Any) -> tuple[float | None, float | None]:
    left, right = _trajectory(prediction), _trajectory(truth)
    if left is None or right is None or left.shape != right.shape:
        return None, None
    distances = np.linalg.norm(left - right, axis=1)
    return float(distances.mean()), float(distances[-1])


def _bootstrap(values: list[float], *, seed: int, iterations: int = 10_000) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "ci95_low": None, "ci95_high": None}
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(iterations, len(array)))
    means = array[indices].mean(axis=1)
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }


def _distribution(values: list[float], *, seed: int, iterations: int = 10_000) -> dict[str, Any]:
    result = _bootstrap(values, seed=seed, iterations=iterations)
    if values:
        result.update(p50=float(np.percentile(values, 50)), p95=float(np.percentile(values, 95)))
    else:
        result.update(p50=None, p95=None)
    return result


def analyze(comparison: dict[str, Any], labels: dict[str, Any], *, seed: int = 42) -> dict[str, Any]:
    records = comparison["records"]
    vanilla = {row["sample_id"]: row for row in records["vanilla:1.0"]}
    summaries: dict[str, Any] = {}
    for name, rows in records.items():
        total = [float(row["metrics"]["total_ms"]) for row in rows]
        wall = [float(row["metrics"]["wall_ms"]) for row in rows]
        output_lengths = [float(row["metrics"].get("output_tokens", 0)) for row in rows]
        gt_ade: list[float] = []
        gt_fde: list[float] = []
        paired_total: list[float] = []
        paired_wall: list[float] = []
        paired_path_ade: list[float] = []
        paired_path_fde: list[float] = []
        paired_speed_ade: list[float] = []
        paired_speed_fde: list[float] = []
        for row in rows:
            sample_id = row["sample_id"]
            truth = labels.get(sample_id)
            ade, fde = _error(row["prediction"].get("speed_waypoints"), truth)
            if ade is not None:
                gt_ade.append(ade)
                gt_fde.append(fde)  # type: ignore[arg-type]
            if name == "vanilla:1.0":
                continue
            base = vanilla[sample_id]
            paired_total.append(float(row["metrics"]["total_ms"]) - float(base["metrics"]["total_ms"]))
            paired_wall.append(float(row["metrics"]["wall_ms"]) - float(base["metrics"]["wall_ms"]))
            for field, target in (("route", "path"), ("speed_waypoints", "speed")):
                left = _trajectory(row["prediction"].get(field))
                right = _trajectory(base["prediction"].get(field))
                if left is None or right is None or left.shape != right.shape:
                    continue
                distance = np.linalg.norm(left - right, axis=1)
                if target == "path":
                    paired_path_ade.append(float(distance.mean()))
                    paired_path_fde.append(float(distance[-1]))
                else:
                    paired_speed_ade.append(float(distance.mean()))
                    paired_speed_fde.append(float(distance[-1]))
        item: dict[str, Any] = {
            "total_ms": _distribution(total, seed=seed + 1),
            "wall_ms": _distribution(wall, seed=seed + 2),
            "fps": float(1000.0 / np.mean(wall)),
            "output_tokens": _distribution(output_lengths, seed=seed + 3),
            "ground_truth_speed_ADE": _distribution(gt_ade, seed=seed + 4),
            "ground_truth_speed_FDE": _distribution(gt_fde, seed=seed + 5),
        }
        if name != "vanilla:1.0":
            item["paired_delta_vs_vanilla"] = {
                "total_ms": _distribution(paired_total, seed=seed + 11),
                "wall_ms": _distribution(paired_wall, seed=seed + 12),
                "path_ADE": _distribution(paired_path_ade, seed=seed + 13),
                "path_FDE": _distribution(paired_path_fde, seed=seed + 14),
                "speed_ADE": _distribution(paired_speed_ade, seed=seed + 15),
                "speed_FDE": _distribution(paired_speed_fde, seed=seed + 16),
            }
        summaries[name] = item
    return {
        "method": "paired frame bootstrap percentile bootstrap 95% CI",
        "seed": seed,
        "iterations": 10_000,
        "label_count": len(labels),
        "summaries": summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels: dict[str, Any] = {}
    with args.labels.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            labels[str(item["sample_id"])] = item["speed_waypoints_xy_m"]
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(analyze(comparison, labels), indent=2) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
