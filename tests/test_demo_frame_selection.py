from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.assets.selection_rules import SelectionConfig, select_curated_frames, validate_selection
from demo.assets import pick_frames


def _phase0_rows() -> list[dict[str, object]]:
    # Phase 0: no right-turn command (2) by issue statement.
    rows = []
    scenarios = ["ScenarioA", "ScenarioB", "ScenarioC"]
    commands = [1, 3, 4, 5, 6, 3, 4, 1, 5, 6]
    for i in range(60):
        scenario = scenarios[i % len(scenarios)]
        rows.append(
            {
                "rgb_path": f"data/simlingo/lb1_split/routes_training/{scenario}/route_{i%5:02d}/rgb/{i:04d}.jpg",
                "scenario": scenario,
                "route": f"route_{i%5:02d}",
                "frame": i,
                "command": commands[i % len(commands)],
                "speed": 0.0 if i in (3, 7, 11) else 3.5 + (i % 5),
                "decision_lon": "go",
                "decision_lat": "straight",
                "hazard": "pedestrian" if i == 10 else "",
            }
        )
    return rows


def _m6_rows() -> list[dict[str, object]]:
    # M6 includes junction/right-turn coverage.
    rows = []
    for i in range(40):
        is_right = i % 10 == 0
        is_junction = is_right or (i % 7 == 0)
        scenario = "M6JunctionRight" if is_right else ("M6Junction" if is_junction else "M6Straight")
        rows.append(
            {
                "rgb_path": f"data/simlingo/m6/routes/{scenario}/route_{i%4:02d}/rgb/{i:04d}.jpg",
                "scenario": scenario,
                "route": f"route_{i%4:02d}",
                "frame": i,
                "command": 2 if is_right else (3 if i % 3 == 0 else 4),
                "speed": 0.05 if i == 5 else 4.0,
                "decision_lon": "turn" if is_junction else "go",
                "decision_lat": "right" if is_right else "straight",
                "is_junction": 1 if is_junction else 0,
                "hazard": "vehicle" if i == 12 else "",
            }
        )
    return rows


def test_selection_is_deterministic_seed_42():
    cfg = SelectionConfig(seed=42, target_count=40)
    a = select_curated_frames(_phase0_rows(), _m6_rows(), cfg)
    b = select_curated_frames(_phase0_rows(), _m6_rows(), cfg)
    assert [x["frame_id"] for x in a] == [x["frame_id"] for x in b]
    assert len(a) == 40


def test_selection_satisfies_issue_constraints():
    cfg = SelectionConfig(seed=42, target_count=40)
    selected = select_curated_frames(_phase0_rows(), _m6_rows(), cfg)
    report = validate_selection(selected, cfg)
    assert report["ok"], report
    assert report["counts"]["total"] == 40
    assert 3 <= report["counts"]["stopped"] <= 4
    assert report["counts"]["hazard"] >= 1
    assert report["counts"]["m6_junction_right_turn"] >= 1
    assert set(report["present_commands"]) >= {1, 2, 3, 4, 5, 6}
    assert len({f["frame_id"] for f in selected}) == 40


def test_no_phase0_right_turn_required_but_m6_covers_right_turn():
    cfg = SelectionConfig(seed=42, target_count=40)
    selected = select_curated_frames(_phase0_rows(), _m6_rows(), cfg)
    assert any(f["source_dataset"] == "m6" and f["command"] == 2 for f in selected)
    # phase0 fixture intentionally has no command 2
    assert not any(f["source_dataset"] == "phase0" and f["command"] == 2 for f in selected)


def test_pick_frames_cli_writes_manifest(tmp_path: Path):
    phase0 = tmp_path / "phase0.csv"
    m6 = tmp_path / "m6.csv"
    out = tmp_path / "selected_frames.json"

    # write fixtures as CSV
    import csv

    p0 = _phase0_rows()
    m6rows = _m6_rows()
    with phase0.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(p0[0].keys()))
        w.writeheader()
        w.writerows(p0)
    with m6.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(m6rows[0].keys()))
        w.writeheader()
        w.writerows(m6rows)

    rc = pick_frames.main([
        "--phase0-csv", str(phase0),
        "--m6-csv", str(m6),
        "--out", str(out),
        "--seed", "42",
        "--count", "40",
    ])
    assert rc == 0
    manifest = json.loads(out.read_text(encoding="utf-8"))
    assert manifest["seed"] == 42
    assert manifest["target_count"] == 40
    assert len(manifest["frames"]) == 40
    assert manifest["validation"]["ok"] is True


def test_pick_frames_missing_csv_returns_clear_error(tmp_path: Path, capsys):
    rc = pick_frames.main([
        "--phase0-csv", str(tmp_path / "missing_phase0.csv"),
        "--m6-csv", str(tmp_path / "missing_m6.csv"),
        "--out", str(tmp_path / "out.json"),
    ])
    assert rc == 2
    err = capsys.readouterr().err
    assert "missing required input" in err
    assert "Phase 1B" in err


def test_enrich_phase0_rows_joins_real_manifest_fields(tmp_path: Path):
    # Minimal Phase0 schema (actual file shape) + real-manifest-like row.
    import csv
    from demo.assets.common import enrich_phase0_rows

    manifest = tmp_path / "manifest_10000.csv"
    mrows = [{
        "sample_id": "abc123", "route_id": "data/simlingo/lb1_split/routes_training/OppositeVehicleRunningRedLight/Town01_route0",
        "frame_id": "133", "image_path": "shard.tar.gz/data/simlingo/lb1_split/routes_training/OppositeVehicleRunningRedLight/Town01_route0/rgb/0133.jpg",
        "command": "4", "next_command": "4", "ego_speed": "4.92", "junction": "False", "junction_distance": "5.0",
        "junction_distance_method": "carla_lane_chord", "scenario": "OppositeVehicleRunningRedLight", "weather": "{}", "hazard_type": "none",
        "metadata_path": "shard.tar.gz/data/simlingo/.../measurements/0133.json.gz", "trajectory_path": "traj.jsonl",
        "boxes_path": "shard.tar.gz/data/simlingo/.../boxes/0133.json.gz", "source_shard": "shard.tar.gz", "dataset_revision": "rev", "split": "train",
    }]
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mrows[0].keys()))
        w.writeheader(); w.writerows(mrows)

    phase0 = [{"scenario":"OppositeVehicleRunningRedLight","route":"Town01_route0","frame":"0133","rgb_path":"data/simlingo/lb1_split/routes_training/OppositeVehicleRunningRedLight/Town01_route0/rgb/0133.jpg","decision_lon":"","decision_lat":""}]
    enriched, stats = enrich_phase0_rows(phase0, manifest)
    assert stats["matched_route_frame"] == 1
    assert stats["unmatched"] == 0
    assert enriched[0]["command"] == "4"
    assert enriched[0]["ego_speed"] == "4.92"
    assert enriched[0]["source_shard"] == "shard.tar.gz"
    # source CSV fields preserved
    assert enriched[0]["rgb_path"].endswith("0133.jpg")


def test_extra_m6_csv_provides_command_6_and_dedups(tmp_path: Path):
    import csv
    from demo.assets.common import read_csv_rows

    phase0 = tmp_path / "phase0.csv"
    m6 = tmp_path / "m6.csv"
    m6_extra = tmp_path / "m6_extra.csv"
    out = tmp_path / "selected_frames.json"

    # Phase0 provides commands 1,3,4,5 but no 2 and no 6.
    p0 = []
    for i in range(40):
        p0.append({
            "rgb_path": f"data/simlingo/lb1_split/routes_training/ScenarioA/route_{i%4:02d}/rgb/{i:04d}.jpg",
            "scenario": "ScenarioA", "route": f"route_{i%4:02d}", "frame": i,
            "command": [1,3,4,5][i % 4], "speed": 0.0 if i in (1,2,3) else 3.0, "hazard": "ped" if i == 8 else "",
        })
    # Primary M6 provides junction/right-turn command 2 only.
    m6rows = []
    for i in range(10):
        m6rows.append({
            "sample_id": f"m6primary{i}", "route_id": f"data/simlingo/m6/routes/M6Junction/route_{i%2:02d}", "frame_id": str(i),
            "image_path": f"shard_primary.tar.gz/data/simlingo/m6/routes/M6Junction/route_{i%2:02d}/rgb/{i:04d}.jpg",
            "scenario": "M6Junction", "command": 2, "ego_speed": 2.0, "junction": "True", "source_shard": "shard_primary.tar.gz", "hazard_type": "none",
        })
    # Extra M6 provides command 6; also includes a duplicate of m6primary0 to test dedup.
    extra = [dict(m6rows[0])]  # duplicate by frame_id
    for i in range(10, 15):
        extra.append({
            "sample_id": f"m6extra{i}", "route_id": f"data/simlingo/m6/routes/M6Straight/route_{i%2:02d}", "frame_id": str(i),
            "image_path": f"shard_extra.tar.gz/data/simlingo/m6/routes/M6Straight/route_{i%2:02d}/rgb/{i:04d}.jpg",
            "scenario": "M6Straight", "command": 6, "ego_speed": 4.0, "junction": "False", "source_shard": "shard_extra.tar.gz", "hazard_type": "none",
        })

    for path, rows in [(phase0,p0),(m6,m6rows),(m6_extra,extra)]:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    rc = pick_frames.main([
        "--phase0-csv", str(phase0), "--m6-csv", str(m6), "--m6-extra-csv", str(m6_extra),
        "--out", str(out), "--seed", "42", "--count", "40", "--min-stopped", "3", "--max-stopped", "4",
    ])
    assert rc == 0
    manifest = json.loads(out.read_text(encoding="utf-8"))
    frames = manifest["frames"]
    assert len(frames) == 40
    assert len({f["frame_id"] for f in frames}) == 40
    cmds = {f["command"] for f in frames}
    assert 6 in cmds
    assert manifest["validation"]["ok"] is True
    # dedup: m6primary0 should appear once and retain primary source_csv attribution
    m6p0 = [f for f in frames if f.get("sample_id") == "m6primary0"]
    assert len(m6p0) <= 1
    if m6p0:
        assert m6p0[0]["source_csv"] == str(m6)
    # command 6 frames come from extra source with metadata preserved
    cmd6 = [f for f in frames if f["command"] == 6]
    assert cmd6
    assert all(f["source_dataset"] == "m6" for f in cmd6)
    assert all(f.get("source_shard") == "shard_extra.tar.gz" for f in cmd6)
    assert all(str(f.get("image_path","")).startswith("shard_extra.tar.gz/") for f in cmd6)


def test_backward_compat_without_extra_m6_csv(tmp_path: Path):
    # Same as existing CLI test behavior: no --m6-extra-csv arg.
    import csv
    phase0 = tmp_path / "phase0.csv"
    m6 = tmp_path / "m6.csv"
    out = tmp_path / "selected_frames.json"
    p0 = _phase0_rows(); m6rows = _m6_rows()
    with phase0.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(p0[0].keys())); w.writeheader(); w.writerows(p0)
    with m6.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(m6rows[0].keys())); w.writeheader(); w.writerows(m6rows)
    rc = pick_frames.main(["--phase0-csv", str(phase0), "--m6-csv", str(m6), "--out", str(out), "--seed", "42", "--count", "40"])
    assert rc == 0
    manifest = json.loads(out.read_text(encoding="utf-8"))
    assert manifest["inputs"]["m6_extra_csv"] is None
    assert manifest["validation"]["ok"] is True


def test_command_5_reported_unavailable_when_missing_everywhere(tmp_path: Path):
    import csv
    phase0 = tmp_path / "phase0.csv"; m6 = tmp_path / "m6.csv"; extra = tmp_path / "extra.csv"; out = tmp_path / "out.json"
    # Phase0 has commands 1,3,4 only (no 5, no 6). Includes stopped + hazard rows.
    p0 = []
    for i in range(40):
        p0.append({
            "rgb_path": f"data/simlingo/lb1_split/routes_training/ScenarioA/route_{i%4:02d}/rgb/{i:04d}.jpg",
            "scenario": "ScenarioA", "route": f"route_{i%4:02d}", "frame": i,
            "command": [1, 3, 4][i % 3], "speed": 0.0 if i in (1, 2, 3) else 3.0,
            "hazard": "pedestrian" if i == 8 else "",
        })
    m6rows = []
    for i in range(10):
        m6rows.append({
            "sample_id": f"m6primary{i}", "route_id": f"data/simlingo/m6/routes/M6Junction/route_{i%2:02d}", "frame_id": str(i),
            "image_path": f"shard_primary.tar.gz/data/simlingo/m6/routes/M6Junction/route_{i%2:02d}/rgb/{i:04d}.jpg",
            "scenario": "M6Junction", "command": 2, "ego_speed": 2.0, "junction": "True", "source_shard": "shard_primary.tar.gz", "hazard_type": "none",
        })
    # extra provides command 6 only, no command 5
    extra_rows = [{
        "sample_id":"m6extra6","route_id":"data/simlingo/m6/routes/M6Straight/route_00","frame_id":"99",
        "image_path":"shard_extra.tar.gz/data/simlingo/m6/routes/M6Straight/route_00/rgb/0099.jpg",
        "scenario":"M6Straight","command":6,"ego_speed":4.0,"junction":"False","source_shard":"shard_extra.tar.gz","hazard_type":"none",
    }]
    for path, rows in [(phase0,p0),(m6,m6rows),(extra,extra_rows)]:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    rc = pick_frames.main(["--phase0-csv",str(phase0),"--m6-csv",str(m6),"--m6-extra-csv",str(extra),"--out",str(out),"--seed","42","--count","40"])
    assert rc == 0
    manifest = json.loads(out.read_text(encoding="utf-8"))
    report = manifest["validation"]
    assert 6 in report["present_commands"]
    assert 5 not in report["present_commands"]
    assert report["unavailable_commands"] == [5]
    assert any("commands unavailable" in w for w in report["warnings"])
