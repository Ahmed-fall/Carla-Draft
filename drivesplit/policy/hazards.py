"""Member 3: small-hazard ground truth from SimLingo's ``boxes/*.json.gz`` files.

The M3 metric "fine-token recall on small hazards (traffic lights, pedestrians)" needs, per frame,
where the hazards are in the image SimLingo sees. SimLingo's data agent writes one box file per frame
next to ``rgb/`` (``team_code/data_agent.py`` L438, ``get_bounding_boxes`` L473+). Relevant entries
(fields used: ``class``, ``position``, ``extent``, ``yaw``, ``num_points``, ``distance``):

* ``walker`` (pedestrians; ``num_points`` = LiDAR hits, used as a visibility filter);
* ``traffic_light_vqa`` (the traffic-light actor; ``traffic_light`` entries are the trigger
  volumes on the road, not the light, so they are not used);
* ``stop_sign_vqa`` (the sign actor; ``stop_sign`` entries are trigger volumes).

``position`` is the actor origin relative to the ego origin in the ego frame (x forward, y right,
z up; ``transfuser_utils.get_relative_transform``). Boxes are projected with SimLingo's own label
convention (bottom-anchored, ``language_labels/utils.py::project_all_corners``), except walkers,
whose CARLA origin is the box centre, and traffic lights (design.md D.8).

Traffic lights: the data agent saves the actor origin (the pole's foot) and ``bounding_box.extent``
but not ``bounding_box.location``. Bottom-anchored, the box therefore covers the pole from the ground
up to ``2 * extent_z`` and the light head sits just above it. The first workstation overlay
(``results/m3_geometry_check.png``, 8 frames, OppositeVehicleRunningRedLight) showed this on every
light: the housing spans about ``z in [2.05, 3.15] * extent_z``. Light boxes are therefore placed at
``z in light_head_ez * extent_z`` (default ``(2.0, 3.2)``); ``light_head_ez: null`` restores
SimLingo's convention. ``scripts/m3_visualize_prior.py`` draws both boxes so the band can be
re-checked on more frames.

A hazard is *small* when its projected box covers at most ``small_max_area_px`` canvas pixels
(default 56 x 56 = one super region on the 896 x 448 canvas): exactly the objects a 56 px merge can
erase.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from drivesplit.policy.geometry import (
    DEFAULT_CAMERA,
    SIMLINGO_CANVAS_WH,
    SIMLINGO_GRID,
    CameraModel,
    RegionGrid,
    box_corners,
    box_region_coverage,
    project_box,
)

HAZARD_CLASS_MAP = {"walker": "pedestrian", "traffic_light_vqa": "traffic_light", "stop_sign_vqa": "stop_sign"}
CENTER_ANCHORED = {"walker"}


@dataclass(frozen=True)
class HazardConfig:
    classes: Tuple[str, ...] = ("walker", "traffic_light_vqa", "stop_sign_vqa")
    max_distance_m: float = 60.0
    small_max_area_px: float = 56.0 * 56.0
    min_area_px: float = 4.0
    min_lidar_points: int = 1  # walkers only (lights/signs carry no reliable count); -1 = unknown kept
    canvas_wh: Tuple[int, int] = SIMLINGO_CANVAS_WH
    light_head_ez: Optional[Tuple[float, float]] = (2.0, 3.2)  # light head band, in units of extent_z

    @classmethod
    def from_cfg(cls, cfg: Optional[Dict[str, Any]]) -> "HazardConfig":
        if not cfg:
            return cls()
        known = {k: v for k, v in cfg.items() if k in cls.__dataclass_fields__}
        if "classes" in known:
            known["classes"] = tuple(known["classes"])
        if "canvas_wh" in known:
            known["canvas_wh"] = tuple(int(x) for x in known["canvas_wh"])
        if known.get("light_head_ez") is not None:
            known["light_head_ez"] = tuple(float(x) for x in known["light_head_ez"])
        return cls(**known)


@dataclass
class FrameHazard:
    simlingo_class: str
    category: str
    box: Tuple[float, float, float, float]  # normalised (u0, v0, u1, v1) on the canvas
    area_px: float
    distance_m: float
    coverage: np.ndarray  # [n_regions]
    small: bool


def boxes_path_for_rgb(rgb_path: Union[str, Path]) -> Path:
    """``.../<route>/rgb/NNNN.jpg`` -> ``.../<route>/boxes/NNNN.json.gz`` (data_agent.py L438)."""
    p = Path(rgb_path)
    if p.parent.name != "rgb" or p.suffix != ".jpg":
        raise ValueError(f"expected .../rgb/NNNN.jpg, got {p}")
    return p.parent.parent / "boxes" / f"{p.stem}.json.gz"


def boxes_member_for_rgb(rgb_member: str) -> str:
    """Archive member name of the box file for an ``rgb_path`` as stored in M5's frame index."""
    parts = rgb_member.replace("\\", "/").split("/")
    if len(parts) < 3 or parts[-2] != "rgb" or not parts[-1].endswith(".jpg"):
        raise ValueError(f"expected 'data/.../rgb/NNNN.jpg', got {rgb_member!r}")
    return "/".join(parts[:-2] + ["boxes", parts[-1][: -len(".jpg")] + ".json.gz"])


def load_boxes(path: Union[str, Path]) -> List[Dict[str, Any]]:
    with gzip.open(Path(path), "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise TypeError(f"{path}: expected a list of boxes, got {type(data).__name__}")
    return data


def hazard_corners(cls: str, pos: Sequence[float], ext: Sequence[float], yaw: float,
                   cfg: HazardConfig = HazardConfig()) -> np.ndarray:
    """Box corners for one SimLingo box: walkers centre-anchored, light heads in ``cfg.light_head_ez``."""
    if cls == "traffic_light_vqa" and cfg.light_head_ez is not None:
        ez = float(ext[2])
        lo, hi = cfg.light_head_ez
        return box_corners(pos, ext, yaw, z_range=(lo * ez, hi * ez))
    return box_corners(pos, ext, yaw, anchor="center" if cls in CENTER_ANCHORED else "bottom")


def frame_hazards(boxes: Iterable[Dict[str, Any]], *, cfg: HazardConfig = HazardConfig(),
                  camera: CameraModel = DEFAULT_CAMERA, grid: RegionGrid = SIMLINGO_GRID) -> List[FrameHazard]:
    out: List[FrameHazard] = []
    w, h = cfg.canvas_wh
    for b in boxes:
        cls = str(b.get("class", ""))
        if cls not in cfg.classes:
            continue
        pos = b.get("position")
        ext = b.get("extent") or [0.15, 0.15, 0.15]  # SimLingo's default when missing
        if pos is None or len(pos) < 3:
            continue
        dist = float(b.get("distance", float(np.linalg.norm(pos))))
        if dist > cfg.max_distance_m or float(pos[0]) <= 0.0:
            continue
        if cls == "walker" and cfg.min_lidar_points >= 0:
            npts = int(b.get("num_points", -1))
            if 0 <= npts < cfg.min_lidar_points:
                continue
        box = project_box(hazard_corners(cls, pos, ext, float(b.get("yaw", 0.0)), cfg), camera)
        if box is None:
            continue
        area = (box[2] - box[0]) * w * (box[3] - box[1]) * h
        if area < cfg.min_area_px:
            continue
        out.append(FrameHazard(simlingo_class=cls, category=HAZARD_CLASS_MAP.get(cls, cls), box=box,
                               area_px=float(area), distance_m=dist, coverage=box_region_coverage(box, grid),
                               small=bool(area <= cfg.small_max_area_px)))
    return out


def hazard_table(per_frame: Sequence[Sequence[Any]], n_regions: int, *, small_only: bool = True,
                 relevant_only: bool = False) -> Dict[str, np.ndarray]:
    """Flatten ``[[hazard, ...] per frame]`` (``FrameHazard`` or synthetic ``Hazard``) for scoring."""
    idx, cov, cat = [], [], []
    for i, hz_list in enumerate(per_frame):
        for hz in hz_list:
            small = getattr(hz, "small", True)
            relevant = getattr(hz, "relevant", True)
            if (small_only and not small) or (relevant_only and not relevant):
                continue
            idx.append(i)
            cov.append(np.asarray(hz.coverage, dtype=np.float64))
            cat.append(getattr(hz, "category", getattr(hz, "cls", "")))
    return {"frame": np.asarray(idx, dtype=np.int64),
            "coverage": np.asarray(cov, dtype=np.float64).reshape(-1, n_regions),
            "category": np.asarray(cat)}


def extract_boxes(csv_path: Union[str, Path], archives_dir: Union[str, Path], out_dir: Union[str, Path]) -> Dict[str, Any]:
    """Extract only the ``boxes/*.json.gz`` files of the frames in ``csv_path`` (column ``rgb_path``).

    Same rules as M5's ``drivesplit.causal.data.extract_frames``: the shard archives are streamed
    read-only, files are written under ``out_dir`` with their archive member path (so they land next
    to the frames M5 extracted when ``out_dir`` is M5's ``data_root``), existing files are kept.
    """
    import csv
    import shutil
    import tarfile

    archives = Path(archives_dir).resolve()
    out = Path(out_dir).resolve()
    if out == archives or archives in out.parents:
        raise ValueError(f"output dir {out} must be outside the read-only archive dir {archives}")
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        wanted = {boxes_member_for_rgb(row["rgb_path"]) for row in csv.DictReader(fh)}
    todo = {m for m in wanted if not (out / m).is_file()}
    skipped, extracted = len(wanted) - len(todo), 0
    for archive in sorted(archives.glob("*.tar.gz")):
        if not todo:
            break
        if not archive.name.startswith("data_"):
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
                with src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                todo.discard(name)
                extracted += 1
                if not todo:
                    break
    return {"wanted": len(wanted), "extracted": extracted, "skipped_existing": skipped, "missing": sorted(todo)}
