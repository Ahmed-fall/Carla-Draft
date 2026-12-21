"""Frame access for M4 and M5 using legacy or pinned M6 indices.

- `extract_frames` streams the compressed SimLingo shards once each (read-only) and writes
  only the rgb/, measurements/ and commentary/ files of the sampled frames to `out_dir`.
- `Phase0FrameSource` reads the sample CSV for frame selection and takes every model input
  (speed, target points, commentary) from the extracted JSON files, because the CSV stores
  values rounded to 2 decimals while the prompt rounds the exact speed to 0.1.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

from drivesplit.offline_data import archive_member, frame_path

PathLike = Union[str, Path]


def member_paths_for(rgb_path: str) -> Dict[str, str]:
    """Archive member names (rgb, measurements, commentary) for one frame's `rgb_path`."""
    parts = rgb_path.replace("\\", "/").split("/")
    if len(parts) < 3 or parts[0] != "data" or parts[-2] != "rgb" or not parts[-1].endswith(".jpg"):
        raise ValueError(f"Expected 'data/.../rgb/NNNN.jpg', got '{rgb_path}'")
    stem = parts[-1][: -len(".jpg")]
    route_dir = "/".join(parts[1:-2])  # simlingo/lb1_split/routes_training/<Scenario>/<Route>
    return {
        "rgb": "/".join(parts),
        "measurements": f"data/{route_dir}/measurements/{stem}.json.gz",
        "commentary": f"commentary/{route_dir}/commentary/{stem}.json.gz",
    }


def _read_rows(csv_path: PathLike) -> List[Dict[str, str]]:
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def extract_frames(csv_path: PathLike, archives_dir: PathLike, out_dir: PathLike, *,
                   include_commentary: bool = True) -> Dict[str, object]:
    """Extract only the sampled frames' rgb/measurements/commentary members into `out_dir`.

    Archives are opened read-only in streaming mode; nothing is written next to them.
    Existing output files are kept (idempotent). Returns counts and the members not found.
    """
    archives = Path(archives_dir).resolve()
    out = Path(out_dir).resolve()
    if out == archives or archives in out.parents:
        raise ValueError(f"Output dir {out} must be outside the read-only archive dir {archives}")

    wanted = set()
    for row in _read_rows(csv_path):
        if "sample_id" in row and "image_path" in row:
            rgb = archive_member(row, "image_path")
            wanted.add(rgb)
            wanted.add(archive_member(row, "metadata_path"))
            if include_commentary:
                wanted.add(member_paths_for(rgb)["commentary"])
        else:
            paths = member_paths_for(row["rgb_path"])
            wanted.update(value for key, value in paths.items() if include_commentary or key != "commentary")

    todo = {m for m in wanted if not (out / m).is_file()}
    skipped = len(wanted) - len(todo)
    extracted = 0

    for archive in sorted(archives.glob("*.tar.gz")):
        if not todo:
            break
        if not archive.name.startswith(("data_", "commentary_")):
            continue
        with tarfile.open(archive, mode="r|gz") as tar:
            for info in tar:
                name = info.name[2:] if info.name.startswith("./") else info.name
                if name not in todo or not info.isfile():
                    continue
                target = out / name
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tar.extractfile(info)
                if src is None:
                    continue
                partial = target.with_name(target.name + ".part")  # renamed only once complete, so an
                try:                                                 # interrupted copy is never taken as done
                    with src, partial.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    os.replace(partial, target)
                finally:
                    partial.unlink(missing_ok=True)
                todo.discard(name)
                extracted += 1
                if not todo:
                    break

    return {"wanted": len(wanted), "extracted": extracted, "skipped_existing": skipped, "missing": sorted(todo)}


def _load_json_gz(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Extract the sample first: python scripts/m5_extract_frames.py --help"
        )
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


@dataclass(frozen=True)
class FrameRecord:
    """Everything the audit needs for one dataset frame (exact values from the JSON files)."""

    frame_id: str
    scenario: str
    route: str
    frame: int
    rgb_path: Path
    speed: float
    target_point: Tuple[float, float]
    target_point_next: Tuple[float, float]
    command: int
    commentary: str
    commentary_template: str
    decision_lon: str
    decision_lat: str
    next_command: Optional[int] = None
    junction_distance_m: Optional[float] = None


class Phase0FrameSource:
    """Indexable source over the phase-0 sample CSV and an extraction directory."""

    def __init__(
        self, csv_path: PathLike, data_root: PathLike, limit: Optional[int] = None,
        *, require_commentary: bool = True,
    ) -> None:
        rows = _read_rows(csv_path)
        self.rows = rows if limit is None else rows[: max(int(limit), 0)]
        self.data_root = Path(data_root)
        self.require_commentary = require_commentary

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[FrameRecord]:
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, idx: int) -> FrameRecord:
        row = self.rows[idx]
        is_m6 = "sample_id" in row and "image_path" in row
        if is_m6:
            paths = member_paths_for(archive_member(row, "image_path"))
            rgb = frame_path(self.data_root, row, "image_path")
            meas = _load_json_gz(frame_path(self.data_root, row, "metadata_path"))
            frame = int(row["frame_id"])
            route = row["route_id"]
            frame_id = row["sample_id"]
            distance = float(row["junction_distance"]) if row.get("junction_distance") else None
        else:
            paths = member_paths_for(row["rgb_path"])
            rgb = self.data_root / paths["rgb"]
            meas = _load_json_gz(self.data_root / paths["measurements"])
            frame = int(row["frame"])
            route = row["route"]
            frame_id = f"{row['scenario']}/{route}/{frame:04d}"
            distance = None
        commentary_path = self.data_root / paths["commentary"]
        if is_m6 and not commentary_path.is_file():
            prefixed = self.data_root / row["source_shard"] / paths["commentary"]
            if prefixed.is_file():
                commentary_path = prefixed
        if self.require_commentary or commentary_path.is_file():
            comm = _load_json_gz(commentary_path)
        else:
            comm = {"commentary": "", "commentary_template": ""}
        if not rgb.is_file():
            raise FileNotFoundError(
                f"{rgb} not found. Extract the sample first: python scripts/m5_extract_frames.py --help"
            )
        tp = meas["target_point"]
        tpn = meas["target_point_next"]
        return FrameRecord(
            frame_id=frame_id,
            scenario=row["scenario"],
            route=route,
            frame=frame,
            rgb_path=rgb,
            speed=float(meas["speed"]),
            target_point=(float(tp[0]), float(tp[1])),
            target_point_next=(float(tpn[0]), float(tpn[1])),
            command=int(meas["command"]),
            commentary=str(comm["commentary"]),
            commentary_template=str(comm["commentary_template"]),
            decision_lon=row.get("decision_lon", ""),
            decision_lat=row.get("decision_lat", ""),
            next_command=int(meas["next_command"]) if meas.get("next_command") is not None else None,
            junction_distance_m=distance,
        )
