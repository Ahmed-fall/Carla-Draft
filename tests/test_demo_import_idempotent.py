from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.assets import import_data


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def test_import_is_idempotent_and_marks_missing_metrics_pending(tmp_path: Path, monkeypatch):
    # Monkeypatch repo_root so schema/report paths resolve inside tmp workspace
    import demo.assets.import_data as idm
    monkeypatch.setattr(idm, "repo_root", lambda: tmp_path)

    # Place schema in expected location
    schema_src = REPO_ROOT / "demo/assets/schema_local.sql"
    schema_dst = tmp_path / "demo/assets/schema_local.sql"
    schema_dst.parent.mkdir(parents=True, exist_ok=True)
    schema_dst.write_text(schema_src.read_text(encoding="utf-8"), encoding="utf-8")

    frame_manifest = tmp_path / "selected_frames.json"
    _write_json(frame_manifest, {
        "source_git_commit": "abc123",
        "generated_at_utc": "2026-01-01T00:00:00Z",
        "frames": [
            {"frame_id": "phase0/A/r/0001", "source_dataset": "phase0", "source_csv": "phase0.csv", "source_row_index": 0,
             "scenario": "A", "route": "r", "frame": 1, "command": 3, "command_name": "STRAIGHT", "speed_mps": 0.0,
             "is_stopped": True, "hazard_tags": [], "decision_lon": "go", "decision_lat": "straight", "rgb_path": "data/x/rgb/0001.jpg"}
        ]
    })
    image_manifest = tmp_path / "image_manifest.json"
    _write_json(image_manifest, {"images": [{"frame_id": "phase0/A/r/0001", "original_path": "o.jpg", "thumbnail_path": "t.jpg", "tile_paths": ["t0.png","t1.png"]}]})
    overlay_manifest = tmp_path / "overlay_manifest.json"
    _write_json(overlay_manifest, {"overlays": [{"overlay_id": "ov1", "frame_or_sample_id": "frame_001", "rho": 0.5, "tile_index": 0, "svg_path": "o.svg", "source_record_path": "comparison.json", "selection_summary": {"num_tokens": 1}}]})

    db = tmp_path / "demo.sqlite"
    args = ["--frame-manifest", str(frame_manifest), "--image-manifest", str(image_manifest), "--overlay-manifest", str(overlay_manifest),
            "--metrics", str(tmp_path / "missing_metrics.csv"), "--m6-profiling", str(tmp_path / "missing_profile.md"), "--db", str(db), "--schema-mode", "local"]

    assert idm.main(args) == 0
    assert idm.main(args) == 0  # idempotent

    conn = sqlite3.connect(str(db))
    try:
        n_frames = conn.execute("select count(*) from frames").fetchone()[0]
        n_overlays = conn.execute("select count(*) from overlays").fetchone()[0]
        n_metrics = conn.execute("select count(*) from metrics").fetchone()[0]
        n_profiles = conn.execute("select count(*) from profiles").fetchone()[0]
        metric_status = conn.execute("select metric_status from metrics where metric_key='metrics:missing_source'").fetchone()[0]
    finally:
        conn.close()

    assert n_frames == 1
    assert n_overlays == 1
    assert n_metrics == 1
    assert n_profiles == 1
    assert metric_status == "missing_source"
