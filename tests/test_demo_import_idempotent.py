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
    overlay_svg = tmp_path / "o.svg"
    overlay_svg.write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8")
    _write_json(overlay_manifest, {"overlays": [{"overlay_id": "ov1", "frame_or_sample_id": "frame_001", "rho": 0.5, "tile_index": 0, "svg_path": str(overlay_svg), "source_record_path": "comparison.json", "selection_summary": {"num_tokens": 1}}]})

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


def _setup_import_workspace(tmp_path: Path, monkeypatch):
    import demo.assets.import_data as idm
    monkeypatch.setattr(idm, "repo_root", lambda: tmp_path)
    schema_src = REPO_ROOT / "demo/assets/schema_local.sql"
    schema_dst = tmp_path / "demo/assets/schema_local.sql"
    schema_dst.parent.mkdir(parents=True, exist_ok=True)
    schema_dst.write_text(schema_src.read_text(encoding="utf-8"), encoding="utf-8")
    return idm


def _base_manifests(tmp_path: Path):
    frame_manifest = tmp_path / "selected_frames.json"
    _write_json(frame_manifest, {
        "source_git_commit": "abc123",
        "generated_at_utc": "2026-01-01T00:00:00Z",
        "frames": [{"frame_id": "phase0/A/r/0001", "source_dataset": "phase0", "source_csv": "phase0.csv", "source_row_index": 0,
                    "scenario": "A", "route": "r", "frame": 1, "command": 3, "command_name": "STRAIGHT", "speed_mps": 0.0,
                    "is_stopped": True, "hazard_tags": [], "decision_lon": "go", "decision_lat": "straight", "rgb_path": "data/x/rgb/0001.jpg"}]
    })
    overlay_manifest = tmp_path / "overlay_manifest.json"
    _write_json(overlay_manifest, {"overlays": []})
    return frame_manifest, overlay_manifest


def test_import_resolves_relpaths_against_static_root(tmp_path: Path, monkeypatch):
    idm = _setup_import_workspace(tmp_path, monkeypatch)
    frame_manifest, overlay_manifest = _base_manifests(tmp_path)
    static_root = tmp_path / "static"
    (static_root / "original").mkdir(parents=True)
    (static_root / "tiles").mkdir(parents=True)
    (static_root / "thumbnails").mkdir(parents=True)
    for rel in ["original/f1.jpg", "thumbnails/f1.jpg", "tiles/f1_t0.png", "tiles/f1_t1.png"]:
        (static_root / rel).write_bytes(b"x")
    image_manifest = tmp_path / "image_manifest.json"
    _write_json(image_manifest, {"images": [{
        "frame_id": "phase0/A/r/0001",
        "original_path": "/content/drive/MyDrive/original/f1.jpg",
        "original_relpath": "original/f1.jpg",
        "thumbnail_path": "/content/drive/MyDrive/thumbnails/f1.jpg",
        "thumbnail_relpath": "thumbnails/f1.jpg",
        "tile_paths": ["/content/drive/MyDrive/tiles/f1_t0.png", "/content/drive/MyDrive/tiles/f1_t1.png"],
        "tile_relpaths": ["tiles/f1_t0.png", "tiles/f1_t1.png"],
    }]})
    db = tmp_path / "demo.sqlite"
    args = ["--frame-manifest", str(frame_manifest), "--image-manifest", str(image_manifest), "--overlay-manifest", str(overlay_manifest),
            "--metrics", str(tmp_path / "missing_metrics.csv"), "--m6-profiling", str(tmp_path / "missing_profile.md"),
            "--db", str(db), "--schema-mode", "local", "--static-root", str(static_root)]
    assert idm.main(args) == 0
    assert idm.main(args) == 0  # idempotent
    conn = sqlite3.connect(str(db))
    try:
        row = conn.execute("select original_image_path, thumbnail_path, tile_0_path, tile_1_path from frames").fetchone()
        n = conn.execute("select count(*) from frames").fetchone()[0]
    finally:
        conn.close()
    assert n == 1
    assert row[0] == str(static_root / "original/f1.jpg")
    assert row[1] == str(static_root / "thumbnails/f1.jpg")
    assert row[2] == str(static_root / "tiles/f1_t0.png")
    assert row[3] == str(static_root / "tiles/f1_t1.png")
    assert not any("/content/drive" in str(v) for v in row)


def test_import_absolute_path_fallback_without_static_root(tmp_path: Path, monkeypatch):
    idm = _setup_import_workspace(tmp_path, monkeypatch)
    frame_manifest, overlay_manifest = _base_manifests(tmp_path)
    # Existing workflow: absolute/path fields only, no static root, no existence validation.
    image_manifest = tmp_path / "image_manifest.json"
    _write_json(image_manifest, {"images": [{"frame_id": "phase0/A/r/0001", "original_path": "o.jpg", "thumbnail_path": "t.jpg", "tile_paths": ["t0.png","t1.png"]}]})
    db = tmp_path / "demo.sqlite"
    args = ["--frame-manifest", str(frame_manifest), "--image-manifest", str(image_manifest), "--overlay-manifest", str(overlay_manifest),
            "--metrics", str(tmp_path / "missing_metrics.csv"), "--m6-profiling", str(tmp_path / "missing_profile.md"),
            "--db", str(db), "--schema-mode", "local"]
    assert idm.main(args) == 0
    conn = sqlite3.connect(str(db))
    try:
        row = conn.execute("select original_image_path, thumbnail_path, tile_0_path, tile_1_path from frames").fetchone()
    finally:
        conn.close()
    assert row == ("o.jpg", "t.jpg", "t0.png", "t1.png")


def test_import_missing_relpath_with_static_root_raises(tmp_path: Path, monkeypatch):
    idm = _setup_import_workspace(tmp_path, monkeypatch)
    frame_manifest, overlay_manifest = _base_manifests(tmp_path)
    static_root = tmp_path / "static"
    static_root.mkdir()
    image_manifest = tmp_path / "image_manifest.json"
    _write_json(image_manifest, {"images": [{
        "frame_id": "phase0/A/r/0001",
        "original_path": "/content/drive/MyDrive/original/f1.jpg",
        "original_relpath": "original/f1.jpg",
        "thumbnail_path": "/content/drive/MyDrive/thumbnails/f1.jpg",
        "thumbnail_relpath": "thumbnails/f1.jpg",
        "tile_paths": ["/content/drive/MyDrive/tiles/f1_t0.png"],
        "tile_relpaths": ["tiles/f1_t0.png"],
    }]})
    db = tmp_path / "demo.sqlite"
    args = ["--frame-manifest", str(frame_manifest), "--image-manifest", str(image_manifest), "--overlay-manifest", str(overlay_manifest),
            "--metrics", str(tmp_path / "missing_metrics.csv"), "--m6-profiling", str(tmp_path / "missing_profile.md"),
            "--db", str(db), "--schema-mode", "local", "--static-root", str(static_root)]
    try:
        idm.main(args)
        assert False, "expected FileNotFoundError"
    except FileNotFoundError as e:
        msg = str(e)
        assert "phase0/A/r/0001" in msg
        assert "tiles/f1_t0.png" in msg or "tile_paths[0]" in msg


def _make_frame(i: int) -> dict:
    return {
        "frame_id": f"m6/frame_{i:03d}", "source_dataset": "m6", "source_csv": "m6.csv", "source_row_index": i,
        "scenario": "S", "route": f"route_{i%3}", "frame": i, "command": 1, "command_name": "LEFT", "speed_mps": 0.0,
        "is_stopped": False, "hazard_tags": [], "decision_lon": "go", "decision_lat": "straight", "rgb_path": f"data/rgb/{i:04d}.jpg",
    }


def _make_image_rec(fid: str) -> dict:
    safe = fid.replace('/', '__')
    return {
        "frame_id": fid,
        "original_path": f"/kaggle/working/original/{safe}.jpg",
        "original_relpath": f"original/{safe}.jpg",
        "thumbnail_path": f"/kaggle/working/thumbnails/{safe}.jpg",
        "thumbnail_relpath": f"thumbnails/{safe}.jpg",
        "tile_paths": [f"/kaggle/working/tiles/{safe}_tile_0.png", f"/kaggle/working/tiles/{safe}_tile_1.png"],
        "tile_relpaths": [f"tiles/{safe}_tile_0.png", f"tiles/{safe}_tile_1.png"],
    }


def _write_static_files(static_root: Path, fid: str):
    safe = fid.replace('/', '__')
    for rel in [f"original/{safe}.jpg", f"thumbnails/{safe}.jpg", f"tiles/{safe}_tile_0.png", f"tiles/{safe}_tile_1.png"]:
        p = static_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")


def test_generated_manifest_import_resolves_kaggle_overlays_and_is_idempotent(tmp_path: Path, monkeypatch):
    idm = _setup_import_workspace(tmp_path, monkeypatch)
    n = 40
    frames = [_make_frame(i) for i in range(n)]
    frame_manifest = tmp_path / "selected_frames.json"
    _write_json(frame_manifest, {"source_git_commit": "abc123", "generated_at_utc": "2026-01-01T00:00:00Z", "frames": frames})
    static_root = tmp_path / "generated" / "static"
    overlay_dir = tmp_path / "generated" / "m2_overlays_40_rho_0.7"
    overlay_dir.mkdir(parents=True)
    image_recs = []
    overlays = []
    for f in frames:
        fid = f["frame_id"]
        _write_static_files(static_root, fid)
        image_recs.append(_make_image_rec(fid))
        safe = fid.replace('/', '__')
        for tile in (0, 1):
            name = f"adaptive-0.7-{safe}-tile{tile}.svg"
            (overlay_dir / name).write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8")
            overlays.append({
                "overlay_id": f"adaptive-0.7-{safe}-tile{tile}",
                "frame_or_sample_id": fid,
                "rho": 0.7,
                "tile_index": tile,
                "svg_path": f"/kaggle/working/Carla-Draft/demo/data/generated/m2_overlays_40_rho_0.7/{name}",
                "source_record_path": "m2_selection_records_40.json",
                "selection_summary": {"num_tokens": 1024, "patch_sizes_present": [14, 28]},
                "generated_at_utc": "2026-12-21T00:00:00Z",
                "source_git_commit": "unknown",
            })
    image_manifest = tmp_path / "generated" / "image_manifest.json"
    _write_json(image_manifest, {"images": image_recs})
    overlay_manifest = tmp_path / "generated" / "m2_overlay_manifest_40.json"
    _write_json(overlay_manifest, {"overlays": overlays})

    # missing metrics/profiling intentionally
    db = tmp_path / "demo.sqlite"
    args = ["--frame-manifest", str(frame_manifest), "--image-manifest", str(image_manifest), "--overlay-manifest", str(overlay_manifest),
            "--metrics", str(tmp_path / "missing_metrics.csv"), "--m6-profiling", str(tmp_path / "missing_profile.md"),
            "--db", str(db), "--schema-mode", "local", "--static-root", str(static_root)]
    assert idm.main(args) == 0
    assert idm.main(args) == 0  # idempotent

    conn = sqlite3.connect(str(db))
    try:
        n_frames = conn.execute("select count(*) from frames").fetchone()[0]
        n_images_joined = conn.execute("select count(*) from frames where original_image_path is not null and thumbnail_path is not null and tile_0_path is not null and tile_1_path is not null").fetchone()[0]
        n_overlays = conn.execute("select count(*) from overlays").fetchone()[0]
        bad_kaggle = conn.execute("select count(*) from overlays where svg_path like '/kaggle/%'").fetchone()[0]
        missing_svg = conn.execute("select count(*) from overlays where svg_path is null or svg_path=''").fetchone()[0]
        per_frame = conn.execute("select frame_or_sample_id, count(*), sum(case when tile_index=0 then 1 else 0 end), sum(case when tile_index=1 then 1 else 0 end) from overlays group by frame_or_sample_id").fetchall()
        metric_status = conn.execute("select metric_status from metrics where metric_key='metrics:missing_source'").fetchone()[0]
        profile = conn.execute("select payload_json from profiles where profile_id='m6_phase0_10000_profiling'").fetchone()[0]
    finally:
        conn.close()

    assert n_frames == 40
    assert n_images_joined == 40
    assert n_overlays == 80
    assert bad_kaggle == 0
    assert missing_svg == 0
    assert len(per_frame) == 40
    assert all(r[1] == 2 and r[2] == 1 and r[3] == 1 for r in per_frame)
    assert metric_status == "missing_source"
    assert json.loads(profile)["status"] == "missing_source"


def test_import_fails_when_overlay_svg_missing_and_db_unchanged(tmp_path: Path, monkeypatch):
    idm = _setup_import_workspace(tmp_path, monkeypatch)
    frame_manifest, _overlay = _base_manifests(tmp_path)
    static_root = tmp_path / "static"
    (static_root / "original").mkdir(parents=True)
    (static_root / "tiles").mkdir(parents=True)
    (static_root / "thumbnails").mkdir(parents=True)
    for rel in ["original/f1.jpg", "thumbnails/f1.jpg", "tiles/f1_t0.png", "tiles/f1_t1.png"]:
        (static_root / rel).write_bytes(b"x")
    image_manifest = tmp_path / "image_manifest.json"
    _write_json(image_manifest, {"images": [{"frame_id":"phase0/A/r/0001","original_relpath":"original/f1.jpg","thumbnail_relpath":"thumbnails/f1.jpg","tile_relpaths":["tiles/f1_t0.png","tiles/f1_t1.png"]}]})
    overlay_manifest = tmp_path / "overlay_manifest.json"
    _write_json(overlay_manifest, {"overlays": [{"overlay_id":"ov1","frame_or_sample_id":"phase0/A/r/0001","rho":0.7,"tile_index":0,"svg_path":"/kaggle/working/nope.svg","source_record_path":"x.json","selection_summary":{}}]})
    db = tmp_path / "demo.sqlite"
    args = ["--frame-manifest", str(frame_manifest), "--image-manifest", str(image_manifest), "--overlay-manifest", str(overlay_manifest),
            "--metrics", str(tmp_path / "missing_metrics.csv"), "--m6-profiling", str(tmp_path / "missing_profile.md"),
            "--db", str(db), "--schema-mode", "local", "--static-root", str(static_root)]
    try:
        idm.main(args)
        assert False, "expected FileNotFoundError"
    except FileNotFoundError as e:
        assert "Overlay SVG missing" in str(e)
    # Validation happens before DB writes; DB should be unchanged (may not even exist).
    if db.exists():
        conn = sqlite3.connect(str(db))
        try:
            tables = {r[0] for r in conn.execute("select name from sqlite_master where type='table'").fetchall()}
            n_frames = conn.execute("select count(*) from frames").fetchone()[0] if "frames" in tables else 0
            n_overlays = conn.execute("select count(*) from overlays").fetchone()[0] if "overlays" in tables else 0
        finally:
            conn.close()
        assert n_frames == 0
        assert n_overlays == 0
    else:
        assert not db.exists()
