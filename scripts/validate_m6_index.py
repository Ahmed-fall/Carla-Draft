"""Validate the committed M6 10K index and its archived result caches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path


EXPECTED_MANIFEST_SHA256 = "b6bc8b46dcbf665c9831ccfcd5b993b602af2289ff4f61ea0770716dc6f56469"
RUN_ID = "aefd3794eff84fd691876be91e36a90e"


def jsonl_ids(data: bytes) -> set[str]:
    return {json.loads(line)["sample_id"] for line in data.decode().splitlines() if line.strip()}


def validate(manifest: Path, sidecar: Path, archive: Path) -> None:
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    ids = {row["sample_id"] for row in rows}
    if len(rows) != 10_000 or len(ids) != 10_000:
        raise ValueError(f"expected 10,000 unique rows, found {len(rows)} / {len(ids)}")
    if len({row["route_id"] for row in rows}) != 610:
        raise ValueError("expected 610 unique routes")
    if {row["split"] for row in rows} != {"train"}:
        raise ValueError("10K manifest is not exclusively the training split")
    commands = Counter(row["command"] for row in rows)
    expected_commands = {"1": 1667, "2": 1666, "3": 1646, "4": 5000, "6": 21}
    if commands != expected_commands:
        raise ValueError(f"unexpected command distribution: {commands}")
    if sum(row.get("junction_distance_method") == "carla_lane_chord" for row in rows) != 9_490:
        raise ValueError("unexpected recorded junction-distance coverage")

    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if manifest_sha != EXPECTED_MANIFEST_SHA256:
        raise ValueError(f"manifest SHA-256 mismatch: {manifest_sha}")
    sidecar_ids = jsonl_ids(sidecar.read_bytes())
    if len(sidecar_ids) != 8_194 or not sidecar_ids.issubset(ids):
        raise ValueError("trajectory sidecar coverage does not match the manifest")

    with zipfile.ZipFile(archive) as bundle:
        prediction_ids = jsonl_ids(bundle.read(f"results/predictions/{RUN_ID}.jsonl"))
        profiling_ids = jsonl_ids(bundle.read(f"results/profiling/{RUN_ID}.jsonl"))
    if prediction_ids != ids or profiling_ids != ids:
        raise ValueError("archived prediction/profiling IDs do not match the manifest")

    print(f"manifest rows={len(rows)} routes=610 sha256={manifest_sha}")
    print(f"sidecar rows={len(sidecar_ids)} prediction/profiling rows={len(prediction_ids)}")
    print(f"commands={dict(commands)} junction_distance=9490 waypoints=8194")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/index/m6/manifest_10000.csv"))
    parser.add_argument("--sidecar", type=Path, default=Path("data/index/m6/manifest_10000_trajectories.jsonl"))
    parser.add_argument("--archive", type=Path, default=Path("DriveSPLIT-M6-10000-results.zip"))
    args = parser.parse_args()
    validate(args.manifest, args.sidecar, args.archive)


if __name__ == "__main__":
    main()
