"""M3 small-hazard ground truth from SimLingo box files."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from drivesplit.policy import hazards as H


def _write(path: Path, boxes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(boxes, fh)


BOXES = [
    {"class": "ego_car", "position": [0, 0, 0], "extent": [2.4, 1.0, 0.8], "yaw": 0.0},
    {"class": "walker", "position": [25.0, 1.0, 0.9], "extent": [0.3, 0.3, 0.9], "yaw": 0.0, "num_points": 12,
     "distance": 25.0},
    {"class": "walker", "position": [25.0, -2.0, 0.9], "extent": [0.3, 0.3, 0.9], "yaw": 0.0, "num_points": 0,
     "distance": 25.1},  # no LiDAR hits: occluded
    {"class": "walker", "position": [6.5, 0.0, 0.9], "extent": [0.6, 0.6, 0.9], "yaw": 0.0, "num_points": 50,
     "distance": 6.0},  # close and wide (~51 x 100 canvas px): larger than one 56 px region, not small
    {"class": "traffic_light_vqa", "position": [30.0, 4.0, 0.0], "extent": [0.3, 0.3, 2.5], "yaw": 0.0, "distance": 30.3},
    {"class": "traffic_light", "position": [12.0, 0.0, 0.0], "extent": [1.5, 1.5, 0.5], "yaw": 0.0},  # trigger volume
    {"class": "walker", "position": [-10.0, 0.0, 0.9], "extent": [0.3, 0.3, 0.9], "num_points": 5},  # behind
    {"class": "walker", "position": [90.0, 0.0, 0.9], "extent": [0.3, 0.3, 0.9], "num_points": 5, "distance": 90.0},
]


def test_paths_follow_simlingo_layout():
    p = H.boxes_path_for_rgb("/d/data/simlingo/x/Scen/Route/rgb/0042.jpg")
    assert p.as_posix() == "/d/data/simlingo/x/Scen/Route/boxes/0042.json.gz"
    assert H.boxes_member_for_rgb("data/simlingo/x/Scen/Route/rgb/0042.jpg") == "data/simlingo/x/Scen/Route/boxes/0042.json.gz"
    with pytest.raises(ValueError):
        H.boxes_path_for_rgb("/d/x.png")
    with pytest.raises(ValueError):
        H.boxes_member_for_rgb("a.jpg")


def test_frame_hazards_filters_and_flags(tmp_path: Path):
    _write(tmp_path / "boxes" / "0000.json.gz", BOXES)
    hz = H.frame_hazards(H.load_boxes(tmp_path / "boxes" / "0000.json.gz"))
    cats = sorted(h.category for h in hz)
    assert cats == ["pedestrian", "pedestrian", "traffic_light"]  # occluded, behind, far and trigger dropped
    near = next(h for h in hz if h.distance_m == 6.0)
    far = next(h for h in hz if h.distance_m == 25.0)
    assert not near.small and far.small and far.area_px < near.area_px
    for h in hz:
        assert h.coverage.sum() == pytest.approx(1.0)
    small_only = H.hazard_table([hz], 128)
    assert small_only["frame"].size == sum(h.small for h in hz)
    assert H.hazard_table([hz], 128, small_only=False)["coverage"].shape == (3, 128)


def test_config_and_bad_file(tmp_path: Path):
    cfg = H.HazardConfig.from_cfg({"classes": ["walker"], "small_max_area_px": 10.0, "unknown": 1})
    assert cfg.classes == ("walker",) and cfg.small_max_area_px == 10.0
    _write(tmp_path / "b.json.gz", {"not": "a list"})
    with pytest.raises(TypeError):
        H.load_boxes(tmp_path / "b.json.gz")
    assert H.frame_hazards([{"class": "walker", "position": [10, 0]}]) == []
    assert np.isclose(H.HazardConfig().small_max_area_px, 56 * 56)


def test_extract_boxes_streams_only_wanted_members(tmp_path: Path):
    import csv
    import io
    import tarfile

    arch = tmp_path / "arch"
    arch.mkdir()
    members = {"data/simlingo/s/Scen/R1/boxes/0001.json.gz": b"a", "data/simlingo/s/Scen/R1/boxes/0002.json.gz": b"b",
               "data/simlingo/s/Scen/R1/rgb/0001.jpg": b"c"}
    with tarfile.open(arch / "data_chunk_001.tar.gz", "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    sample = tmp_path / "s.csv"
    with sample.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rgb_path"])
        w.writeheader()
        w.writerow({"rgb_path": "data/simlingo/s/Scen/R1/rgb/0001.jpg"})
        w.writerow({"rgb_path": "data/simlingo/s/Scen/R9/rgb/0001.jpg"})
    out = tmp_path / "out"
    res = H.extract_boxes(sample, arch, out)
    assert res["extracted"] == 1 and len(res["missing"]) == 1
    assert (out / "data/simlingo/s/Scen/R1/boxes/0001.json.gz").read_bytes() == b"a"
    assert not (out / "data/simlingo/s/Scen/R1/boxes/0002.json.gz").exists()
    assert H.extract_boxes(sample, arch, out)["skipped_existing"] == 1
    with pytest.raises(ValueError):
        H.extract_boxes(sample, arch, arch / "inside")
