"""Unit tests for Bench2Drive splits, junction suite (PSR/D50), workstation GPU queue, and CSV logging."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from drivesplit.carla.junction_suite import (
    JunctionTrialResult,
    build_capped_junction_suite,
    estimate_d50_distance,
    evaluate_junction_suite,
    save_junction_suite_manifest,
)
from drivesplit.carla.metrics import aggregate_multi_seed_results, parse_bench2drive_results
from drivesplit.carla.route_splits import (
    BENCH2DRIVE_44_SCENARIOS,
    create_dev10_split,
    create_stratified44_split,
    generate_synthetic_bench2drive_xml,
)
from drivesplit.interfaces import NavigationCommand
from drivesplit.utils.experiment_logger import log_experiment_run, read_experiment_log
from drivesplit.utils.gpu_queue import WorkstationGPUQueue


def test_dev10_and_stratified44_splits_from_synthetic_220(tmp_path: Path) -> None:
    src_xml = generate_synthetic_bench2drive_xml(tmp_path / "b2d220.xml", routes_per_skill=5)

    strat_xml = tmp_path / "stratified44.xml"
    strat_manifest = create_stratified44_split(src_xml, strat_xml, seed=42)
    assert strat_manifest["num_routes"] == len(BENCH2DRIVE_44_SCENARIOS) == 44
    assert strat_manifest["num_unique_scenarios"] == 44
    assert len(strat_manifest["emergency_brake_route_ids"]) > 0
    assert len(ET.parse(strat_xml).getroot().findall("route")) == 44

    strat_manifest_2 = create_stratified44_split(src_xml, tmp_path / "strat44_b.xml", seed=42)
    assert strat_manifest["routes"] == strat_manifest_2["routes"]

    dev10_xml = tmp_path / "dev10.xml"
    dev10_manifest = create_dev10_split(src_xml, dev10_xml, seed=42)
    assert dev10_manifest["num_routes"] == 10
    assert dev10_manifest["num_unique_scenarios"] == 10
    assert len(ET.parse(dev10_xml).getroot().findall("route")) == 10


def test_scoped_junction_suite_cap_psr_and_d50(tmp_path: Path) -> None:
    specs = build_capped_junction_suite(max_junctions=20, distances_m=(15.0, 30.0, 50.0), exits_per_junction=2)
    assert len(specs) == 120  # 20 x 3 x 2 cap
    manifest_path = save_junction_suite_manifest(specs, tmp_path / "junction_suite.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["num_trials"] == 120
    assert manifest["num_junctions"] == 20

    # Synthetic rollout results:
    # At 15m: 0% follow, at 30m: 50% follow (1 of 2 exits), at 50m: 100% follow & succeed -> D50 == 30.0m
    results = [
        JunctionTrialResult("j0_15_l", "J00", 15.0, int(NavigationCommand.LEFT), "J00_15", False, True),
        JunctionTrialResult("j0_15_s", "J00", 15.0, int(NavigationCommand.STRAIGHT), "J00_15", False, True),
        JunctionTrialResult("j0_30_l", "J00", 30.0, int(NavigationCommand.LEFT), "J00_30", False, True),
        JunctionTrialResult("j0_30_s", "J00", 30.0, int(NavigationCommand.STRAIGHT), "J00_30", True, True),
        JunctionTrialResult("j0_50_l", "J00", 50.0, int(NavigationCommand.LEFT), "J00_50", True, True),
        JunctionTrialResult("j0_50_s", "J00", 50.0, int(NavigationCommand.STRAIGHT), "J00_50", True, True),
    ]
    summary = evaluate_junction_suite(results)
    assert summary.num_trials == 6
    assert summary.num_paired_states == 3
    assert summary.cfr == pytest.approx(50.0)
    assert summary.psr == pytest.approx(100.0 / 3.0)  # Only J00_50 passed both exits
    assert summary.d50_m == pytest.approx(30.0)
    assert estimate_d50_distance({10.0: 0.2, 30.0: 0.8}) == pytest.approx(20.0)


def test_workstation_sequential_gpu_queue(tmp_path: Path) -> None:
    q = WorkstationGPUQueue(tmp_path / ".gpu_queue")
    j1 = q.submit(member="M1", job_type="carla_eval", command=[sys.executable, "-c", "print('job1')"])
    j2 = q.submit(member="M3", job_type="train_ppo", command=[sys.executable, "-c", "print('job2')"])
    j3 = q.submit(member="M6", job_type="profile", command=[sys.executable, "-c", "print('job3')"])

    assert q.cancel(j3.job_id) is True
    assert len(q.list_jobs(status="queued")) == 2

    finished = q.drain(gpu_id=0)
    assert [j.job_id for j in finished] == [j1.job_id, j2.job_id]
    assert all(j.status == "completed" and j.exit_code == 0 for j in finished)
    assert "job1" in Path(finished[0].log_file).read_text(encoding="utf-8")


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


def test_experiment_csv_logger_with_command_metrics(tmp_path: Path) -> None:
    csv_path = tmp_path / "experiment_log.csv"
    log_experiment_run(
        run_id="drivesplit_strat44_s42",
        member="M1",
        phase="phase2",
        method="drivesplit",
        seed=42,
        rho=0.50,
        eval_mode="latency_injected",
        split="stratified44",
        ds=84.2,
        sr=65.9,
        rc=96.1,
        is_score=0.88,
        cfr=88.5,
        psr=76.0,
        d50_m=24.0,
        d_feas_m=18.5,
        csi=0.91,
        cis=0.42,
        ms_per_frame=54.3,
        csv_path=csv_path,
    )
    rows = read_experiment_log(csv_path)
    assert len(rows) == 1
    assert rows[0]["run_id"] == "drivesplit_strat44_s42"
    assert float(rows[0]["psr"]) == pytest.approx(76.0)
    assert float(rows[0]["commitment_gap_m"]) == pytest.approx(5.5)
    assert float(rows[0]["csi"]) == pytest.approx(0.91)
