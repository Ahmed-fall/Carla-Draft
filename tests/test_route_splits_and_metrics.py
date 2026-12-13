"""Unit tests for Bench2Drive route splits, metrics parsing, and CSV experiment logging."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from drivesplit.carla.metrics import aggregate_multi_seed_results, parse_bench2drive_results
from drivesplit.carla.route_splits import (
    BENCH2DRIVE_44_SCENARIOS,
    create_dev10_split,
    create_stratified44_split,
    generate_synthetic_bench2drive_xml,
)
from drivesplit.utils.experiment_logger import log_experiment_run, read_experiment_log


def test_dev10_and_stratified44_splits_from_synthetic_220(tmp_path: Path) -> None:
    src_xml = generate_synthetic_bench2drive_xml(tmp_path / "b2d220.xml", routes_per_skill=5)

    strat_xml = tmp_path / "stratified44.xml"
    strat_manifest = create_stratified44_split(src_xml, strat_xml, seed=42)
    assert strat_manifest["num_routes"] == len(BENCH2DRIVE_44_SCENARIOS) == 44
    assert strat_manifest["num_unique_scenarios"] == 44
    assert len(strat_manifest["emergency_brake_route_ids"]) > 0
    assert len(ET.parse(strat_xml).getroot().findall("route")) == 44

    # Determinism check
    strat_manifest_2 = create_stratified44_split(src_xml, tmp_path / "strat44_b.xml", seed=42)
    assert strat_manifest["routes"] == strat_manifest_2["routes"]

    dev10_xml = tmp_path / "dev10.xml"
    dev10_manifest = create_dev10_split(src_xml, dev10_xml, seed=42)
    assert dev10_manifest["num_routes"] == 10
    assert dev10_manifest["num_unique_scenarios"] == 10
    assert len(ET.parse(dev10_xml).getroot().findall("route")) == 10


def test_parse_bench2drive_results_and_multiseed_aggregation(tmp_path: Path) -> None:
    def _write_ckpt(path: Path, scores_list: list[tuple[float, float, float, str]]) -> Path:
        payload = {
            "_checkpoint": {
                "records": [
                    {
                        "status": st,
                        "scores": {
                            "score_composed": ds,
                            "score_route": rc,
                            "score_penalty": pen,
                        },
                    }
                    for ds, rc, pen, st in scores_list
                ]
            }
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    p1 = _write_ckpt(
        tmp_path / "s42.json",
        [
            (100.0, 100.0, 1.0, "Completed"),
            (50.0, 100.0, 0.5, "Completed"),
        ],
    )
    p2 = _write_ckpt(
        tmp_path / "s43.json",
        [
            (100.0, 100.0, 1.0, "Completed"),
            (100.0, 100.0, 1.0, "Completed"),
        ],
    )
    s1 = parse_bench2drive_results(p1)
    s2 = parse_bench2drive_results(p2)

    assert s1.ds == pytest.approx(75.0)
    assert s1.sr == pytest.approx(50.0)
    assert s1.rc == pytest.approx(100.0)
    assert s1.is_score == pytest.approx(0.75)

    agg = aggregate_multi_seed_results([s1, s2])
    assert agg["ds_mean"] == pytest.approx(87.5)
    assert agg["sr_mean"] == pytest.approx(75.0)
    assert agg["sr_std"] > 0.0


def test_experiment_csv_logger(tmp_path: Path) -> None:
    csv_path = tmp_path / "experiment_log.csv"
    log_experiment_run(
        run_id="vanilla_dev10_s42",
        member="M1",
        phase="phase0",
        method="vanilla",
        seed=42,
        rho=1.0,
        eval_mode="standard",
        split="dev10",
        ds=82.4,
        sr=60.0,
        rc=95.2,
        is_score=0.86,
        ms_per_frame=94.2,
        csv_path=csv_path,
    )
    rows = read_experiment_log(csv_path)
    assert len(rows) == 1
    assert rows[0]["run_id"] == "vanilla_dev10_s42"
    assert rows[0]["member"] == "M1"
    assert float(rows[0]["ds"]) == pytest.approx(82.4)
