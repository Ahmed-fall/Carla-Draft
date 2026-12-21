"""Tests for drivesplit.causal.data: selective archive extraction and the phase-0 frame source."""

from __future__ import annotations

import csv
import gzip
import io
import json
import tarfile
from pathlib import Path

import pytest

from drivesplit.causal.data import (
    FrameRecord,
    Phase0FrameSource,
    extract_frames,
    member_paths_for,
)

SCEN = "VehicleTurningRoute"
ROUTE = "Town10_Rep0_Town10HD_Scenario4_29_route0_01_11_19_53_07"
BASE = f"simlingo/lb1_split/routes_training/{SCEN}/{ROUTE}"
RGB = f"data/{BASE}/rgb/0018.jpg"

CSV_HEADER = (
    "scenario,route,frame,town,speed,target_speed,tp_x,tp_y,tpn_x,tpn_y,command,junction,hazards,brake,"
    "aug_translation,cause_class,cause_visible,decision_lon,decision_lat,template,commentary,rgb_path,speed_bin"
).split(",")

MEAS = {
    "speed": 5.04999,  # CSV says 5.05 -> round(.,1) would give 5.1; exact value gives 5.0
    "target_point": [9.70123, -0.01234],
    "target_point_next": [23.6011, 18.5099],
    "command": 4,
    "next_command": 1,
    "route": [[2.55, 0.0]] * 40,
}
COMM = {
    "commentary": "Follow the route. Accelerate to follow the maroon car that is to the front.",
    "commentary_template": "Follow the route. Accelerate to follow the <OBJECT>.",
    "placeholder": {"<OBJECT>": "maroon car that is to the front"},
    "cause_object": None,
    "cause_object_string": "maroon car that is to the front",
    "cause_object_visible_in_image": True,
    "scenario_name": SCEN,
    "image": "rgb/0018.jpg",
}


def _gz_json(obj) -> bytes:
    return gzip.compress(json.dumps(obj).encode())


def _add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


@pytest.fixture()
def archives(tmp_path: Path) -> Path:
    d = tmp_path / "datasets"
    d.mkdir()
    with tarfile.open(d / f"data_simlingo_lb1_split_routes_training_{SCEN}_chunk_002.tar.gz", "w:gz") as t:
        _add(t, RGB, b"\xff\xd8fakejpeg")
        _add(t, f"data/{BASE}/measurements/0018.json.gz", _gz_json(MEAS))
        _add(t, f"data/{BASE}/lidar/0018.laz", b"lidar")  # must NOT be extracted
        _add(t, f"data/{BASE}/rgb_augmented/0018.jpg", b"aug")  # must NOT be extracted
        _add(t, f"data/{BASE}/rgb/0019.jpg", b"other frame")  # not in the sample
    with tarfile.open(d / f"commentary_simlingo_lb1_split_routes_training_{SCEN}_chunk_001.tar.gz", "w:gz") as t:
        _add(t, f"commentary/{BASE}/commentary/0018.json.gz", _gz_json(COMM))
        _add(t, f"commentary/{BASE}/commentary/0019.json.gz", _gz_json(COMM))
    return d


@pytest.fixture()
def sample_csv(tmp_path: Path) -> Path:
    p = tmp_path / "phase0_sample.csv"
    row = dict.fromkeys(CSV_HEADER, "")
    row.update(
        scenario=SCEN, route=ROUTE, frame="18", speed="5.05", tp_x="9.7", tp_y="-0.01", tpn_x="23.6",
        tpn_y="18.51", command="4", decision_lon="accel", decision_lat="straight",
        template=COMM["commentary_template"], commentary=COMM["commentary"], rgb_path=RGB,
    )
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_HEADER)
        w.writeheader()
        w.writerow(row)
    return p


def _snapshot(d: Path):
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes()) for p in d.iterdir()}


def test_member_paths_for_rgb_path() -> None:
    m = member_paths_for(RGB)
    assert m == {
        "rgb": RGB,
        "measurements": f"data/{BASE}/measurements/0018.json.gz",
        "commentary": f"commentary/{BASE}/commentary/0018.json.gz",
    }


def test_member_paths_rejects_non_rgb_paths() -> None:
    with pytest.raises(ValueError):
        member_paths_for(f"data/{BASE}/rgb_augmented/0018.jpg")


def test_extract_only_wanted_members(archives: Path, sample_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    stats = extract_frames(sample_csv, archives, out)
    files = sorted(str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*") if p.is_file())
    assert files == sorted(member_paths_for(RGB).values())
    assert stats == {"wanted": 3, "extracted": 3, "skipped_existing": 0, "missing": []}


def test_extract_does_not_modify_archives(archives: Path, sample_csv: Path, tmp_path: Path) -> None:
    before = _snapshot(archives)
    extract_frames(sample_csv, archives, tmp_path / "out")
    assert _snapshot(archives) == before


def test_extract_is_idempotent(archives: Path, sample_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    extract_frames(sample_csv, archives, out)
    stats = extract_frames(sample_csv, archives, out)
    assert stats["extracted"] == 0 and stats["skipped_existing"] == 3


def test_interrupted_extract_leaves_no_truncated_file(archives: Path, sample_csv: Path, tmp_path: Path,
                                                      monkeypatch) -> None:
    """Ctrl-C mid-copy must not leave a half-written member that the next run skips as existing."""
    import shutil

    from drivesplit.causal import data as D

    out = tmp_path / "out"
    real_copy = shutil.copyfileobj

    def half_then_interrupt(src, dst, *a, **k):
        dst.write(src.read(5))
        raise KeyboardInterrupt

    monkeypatch.setattr(D.shutil, "copyfileobj", half_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        extract_frames(sample_csv, archives, out)
    assert not [f for f in out.rglob("*") if f.is_file()]  # neither a truncated member nor a leftover temp file

    monkeypatch.setattr(D.shutil, "copyfileobj", real_copy)
    stats = extract_frames(sample_csv, archives, out)
    assert stats["extracted"] == 3 and stats["skipped_existing"] == 0
    with gzip.open(out / member_paths_for(RGB)["measurements"], "rt", encoding="utf-8") as fh:
        json.load(fh)  # complete file


def test_extract_refuses_output_inside_archive_dir(archives: Path, sample_csv: Path) -> None:
    with pytest.raises(ValueError):
        extract_frames(sample_csv, archives, archives / "extracted")


def test_extract_reports_missing_members(archives: Path, sample_csv: Path, tmp_path: Path) -> None:
    (archives / f"commentary_simlingo_lb1_split_routes_training_{SCEN}_chunk_001.tar.gz").unlink()
    stats = extract_frames(sample_csv, archives, tmp_path / "out")
    assert stats["missing"] == [member_paths_for(RGB)["commentary"]]


def test_frame_source_uses_exact_measurements(archives: Path, sample_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    extract_frames(sample_csv, archives, out)
    src = Phase0FrameSource(sample_csv, out)
    assert len(src) == 1
    rec = src[0]
    assert isinstance(rec, FrameRecord)
    assert rec.frame_id == f"{SCEN}/{ROUTE}/0018"
    assert rec.scenario == SCEN and rec.route == ROUTE and rec.frame == 18
    assert rec.speed == pytest.approx(5.04999)  # from json, not the rounded CSV
    assert rec.target_point == pytest.approx((9.70123, -0.01234))
    assert rec.target_point_next == pytest.approx((23.6011, 18.5099))
    assert rec.command == 4 and rec.next_command == 1
    assert rec.commentary == COMM["commentary"]
    assert rec.commentary_template == COMM["commentary_template"]
    assert rec.decision_lon == "accel" and rec.decision_lat == "straight"
    assert rec.rgb_path == out / RGB and rec.rgb_path.is_file()


def test_frame_source_limit_and_iteration(archives: Path, sample_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    extract_frames(sample_csv, archives, out)
    assert [r.frame for r in Phase0FrameSource(sample_csv, out, limit=1)] == [18]
    assert len(Phase0FrameSource(sample_csv, out, limit=0)) == 0


def test_frame_source_missing_files_raise_clearly(sample_csv: Path, tmp_path: Path) -> None:
    src = Phase0FrameSource(sample_csv, tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="m5_extract_frames"):
        src[0]
