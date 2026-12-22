from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.assets.frame_extraction import member_paths_for, normalize_rgb_member_path


def test_normalize_legacy_phase0_path():
    p = "data/simlingo/lb1_split/routes_training/ScenarioA/route_00/rgb/0001.jpg"
    assert normalize_rgb_member_path(p) == p


def test_normalize_m6_shard_prefixed_path():
    shard = "data_simlingo_lb1_split_routes_training_OppositeVehicleRunningRedLight_chunk_001.tar.gz"
    member = "data/simlingo/lb1_split/routes_training/OppositeVehicleRunningRedLight/Town04_route0/rgb/0047.jpg"
    p = shard + "/" + member
    assert normalize_rgb_member_path(p) == member
    assert normalize_rgb_member_path(p, source_shard=shard) == member


def test_member_paths_for_m6():
    shard = "data_simlingo_x_chunk_001.tar.gz"
    rgb = shard + "/data/simlingo/lb1_split/routes_training/Sc/Route/rgb/0047.jpg"
    got = member_paths_for(rgb, source_shard=shard)
    assert got["rgb"] == "data/simlingo/lb1_split/routes_training/Sc/Route/rgb/0047.jpg"
    assert got["measurements"] == "data/simlingo/lb1_split/routes_training/Sc/Route/measurements/0047.json.gz"
    assert got["commentary"] == "commentary/simlingo/lb1_split/routes_training/Sc/Route/commentary/0047.json.gz"


def test_invalid_path_raises():
    with pytest.raises(ValueError):
        normalize_rgb_member_path("foo/bar.jpg")
