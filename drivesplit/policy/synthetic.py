"""Member 3: synthetic driving scenes for CPU verification of the budget policy (no SimLingo needed).

Purpose: check the *mechanics* of M3 (conditioning, PPO, Lagrangian budget control, metrics) end to
end on a CPU before the 24 GB workstation exists. Numbers from these scenes are never reported as
driving results (design.md D.9).

A scene is drawn on SimLingo's canvas (896 x 448, i.e. the 1024 x 359 crop resized) with the same
camera model as the real data (``geometry.CameraModel``):

* sky gradient, ground, a road band along the commanded path and lane marks;
* distractors: high-texture facades and foliage off the road (they raise pixel entropy, so an
  entropy rule such as APT spends tokens on them);
* hazards: pedestrians (walkers) and traffic lights placed in 3D in the ego frame and projected
  with SimLingo's box convention. A hazard is *relevant* when it lies on the commanded path
  within the stopping look-ahead (pedestrian) or near the junction / path ahead (light); the rest
  are placed on far sidewalks and are irrelevant.

Ground truth per hazard: class, relevance, 3D box, normalised 2D box, region coverage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from drivesplit.policy.command_prior import (
    CMD_FOLLOW,
    CMD_LANE_LEFT,
    CMD_LANE_RIGHT,
    CMD_LEFT,
    CMD_RIGHT,
    CMD_STRAIGHT,
    DEFAULT_PRIOR_CFG,
    CommandPriorConfig,
    stopping_lookahead_m,
)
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

COMMAND_WEIGHTS = {CMD_FOLLOW: 0.45, CMD_LEFT: 0.15, CMD_RIGHT: 0.15, CMD_STRAIGHT: 0.1,
                   CMD_LANE_LEFT: 0.075, CMD_LANE_RIGHT: 0.075}


@dataclass
class Hazard:
    cls: str  # walker | traffic_light
    relevant: bool
    position: Tuple[float, float, float]
    extent: Tuple[float, float, float]
    anchor: str
    box: Tuple[float, float, float, float]  # normalised (u0, v0, u1, v1)
    coverage: np.ndarray  # [n_regions], sums to 1

    @property
    def area_px(self) -> float:
        w, h = SIMLINGO_CANVAS_WH
        return (self.box[2] - self.box[0]) * w * (self.box[3] - self.box[1]) * h


@dataclass
class SyntheticFrame:
    frame_id: str
    speed: float
    command: int
    dist_to_command: Optional[float]
    image: np.ndarray  # uint8 RGB [448, 896, 3]
    hazards: List[Hazard] = field(default_factory=list)


def _path_y(x: np.ndarray, command: int, dist: Optional[float], cfg: CommandPriorConfig) -> np.ndarray:
    """Lateral offset (y right) of the true commanded path at forward distance x."""
    x = np.asarray(x, dtype=np.float64)
    y = np.zeros_like(x)
    if command in (CMD_LEFT, CMD_RIGHT) and dist is not None:
        side = -1.0 if command == CMD_LEFT else 1.0
        r = cfg.turn_radius_m
        dx = np.clip(x - dist, 0.0, r)
        y = side * (r - np.sqrt(np.maximum(r * r - dx * dx, 0.0)))
    elif command in (CMD_LANE_LEFT, CMD_LANE_RIGHT):
        side = -1.0 if command == CMD_LANE_LEFT else 1.0
        a, b = cfg.start_m + 2.0, cfg.start_m + 2.0 + cfg.lane_change_len_m
        t = np.clip((x - a) / (b - a), 0.0, 1.0)
        y = side * cfg.lane_width_m * t * t * (3.0 - 2.0 * t)
    return y


def _to_px(un: np.ndarray, vn: np.ndarray, wh: Tuple[int, int]) -> np.ndarray:
    return np.stack([un * wh[0], vn * wh[1]], axis=-1).astype(np.int32)


def _draw_scene_base(img: np.ndarray, rng: np.random.Generator, command: int, dist: Optional[float],
                     camera: CameraModel, cfg: CommandPriorConfig) -> None:
    import cv2

    h, w = img.shape[:2]
    horizon = int(h * (camera.height / 2.0) / camera.kept_rows)
    top = np.array(rng.uniform(150, 200, 3), dtype=np.float64)
    for r in range(horizon):
        img[r] = np.clip(top + (r / max(horizon, 1)) * 40.0, 0, 255).astype(np.uint8)
    img[horizon:] = np.array(rng.uniform(70, 100, 3), dtype=np.uint8)
    # road along the true path
    xs = np.linspace(3.0, 80.0, 120)
    ys = _path_y(xs, command, dist, cfg)
    left = np.stack([xs, ys - 3.5, np.zeros_like(xs)], -1)
    right = np.stack([xs, ys + 3.5, np.zeros_like(xs)], -1)
    ul, vl, okl = camera.project(left)
    ur, vr, okr = camera.project(right)
    ok = okl & okr
    if ok.sum() >= 2:
        poly = np.concatenate([_to_px(ul[ok], vl[ok], (w, h)), _to_px(ur[ok], vr[ok], (w, h))[::-1]])
        cv2.fillPoly(img, [poly], color=(55, 55, 60))
        mark = np.stack([xs, ys, np.zeros_like(xs)], -1)
        um, vm, okm = camera.project(mark)
        pts = _to_px(um[okm], vm[okm], (w, h))
        for i in range(0, len(pts) - 1, 4):
            cv2.line(img, tuple(int(c) for c in pts[i]), tuple(int(c) for c in pts[i + 1]), (220, 220, 220), 2)


def _draw_distractors(img: np.ndarray, rng: np.random.Generator, n: int) -> None:
    h, w = img.shape[:2]
    for _ in range(n):
        bw, bh = int(rng.integers(40, 140)), int(rng.integers(40, 140))
        side = rng.random() < 0.5
        x0 = int(rng.integers(0, max(1, w // 3 - bw))) if side else int(rng.integers(2 * w // 3, max(2 * w // 3 + 1, w - bw)))
        y0 = int(rng.integers(0, max(1, int(h * 0.75) - bh)))
        tex = rng.integers(0, 255, size=(bh, bw, 3), dtype=np.uint8)
        if rng.random() < 0.5:  # foliage: greenish noise
            tex[..., 0] //= 3
            tex[..., 2] //= 3
        img[y0:y0 + bh, x0:x0 + bw] = tex


def _draw_hazard(img: np.ndarray, hz: Hazard, rng: np.random.Generator) -> None:
    import cv2

    h, w = img.shape[:2]
    u0, v0, u1, v1 = hz.box
    p0 = (int(u0 * w), int(v0 * h))
    p1 = (max(int(u1 * w), p0[0] + 1), max(int(v1 * h), p0[1] + 1))
    if hz.cls == "walker":
        colour = tuple(int(c) for c in rng.integers(150, 255, 3))
        cv2.rectangle(img, p0, p1, colour, thickness=-1)
        cv2.rectangle(img, p0, p1, (10, 10, 10), thickness=1)
    else:
        cv2.rectangle(img, p0, p1, (20, 20, 20), thickness=-1)
        cy = (p0[1] + p1[1]) // 2
        cx = (p0[0] + p1[0]) // 2
        r = max(1, min(p1[0] - p0[0], p1[1] - p0[1]) // 3)
        cv2.circle(img, (cx, cy), r, (255, 40, 40) if rng.random() < 0.5 else (40, 255, 40), thickness=-1)


def _make_hazard(cls: str, relevant: bool, pos: Tuple[float, float, float], camera: CameraModel,
                 grid: RegionGrid) -> Optional[Hazard]:
    extent = (0.3, 0.3, 0.9) if cls == "walker" else (0.25, 0.25, 0.5)
    anchor = "center" if cls == "walker" else "bottom"
    box = project_box(box_corners(pos, extent, 0.0, anchor=anchor), camera)
    if box is None:
        return None
    return Hazard(cls=cls, relevant=relevant, position=pos, extent=extent, anchor=anchor, box=box,
                  coverage=box_region_coverage(box, grid))


def generate_frame(index: int, seed: int, *, camera: CameraModel = DEFAULT_CAMERA, grid: RegionGrid = SIMLINGO_GRID,
                   cfg: CommandPriorConfig = DEFAULT_PRIOR_CFG,
                   canvas_wh: Tuple[int, int] = SIMLINGO_CANVAS_WH) -> SyntheticFrame:
    rng = np.random.default_rng([int(seed), int(index)])
    cmds = list(COMMAND_WEIGHTS)
    command = int(rng.choice(cmds, p=np.array([COMMAND_WEIGHTS[c] for c in cmds])))
    speed = float(rng.uniform(0.0, 15.0))
    dist = float(int(rng.uniform(10.0, 35.0))) if command in (CMD_LEFT, CMD_RIGHT, CMD_STRAIGHT) else None
    look = stopping_lookahead_m(speed, cfg)
    img = np.zeros((canvas_wh[1], canvas_wh[0], 3), dtype=np.uint8)
    _draw_scene_base(img, rng, command, dist, camera, cfg)
    _draw_distractors(img, rng, int(rng.integers(2, 6)))

    hazards: List[Hazard] = []
    end = look if dist is None else max(look, dist + cfg.exit_len_m)
    for _ in range(int(rng.integers(1, 4))):  # relevant pedestrians on the path
        x = float(rng.uniform(8.0, max(9.0, end)))
        y = float(_path_y(np.array([x]), command, dist, cfg)[0] + rng.uniform(-1.5, 1.5))
        hz = _make_hazard("walker", True, (x, y, 0.9), camera, grid)
        if hz is not None:
            hazards.append(hz)
    if rng.random() < 0.7:  # relevant traffic light near the junction / ahead
        x = float(dist if dist is not None else rng.uniform(15.0, 45.0))
        y = float(_path_y(np.array([x]), command, dist, cfg)[0] + rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 4.5))
        hz = _make_hazard("traffic_light", True, (x, y, float(rng.uniform(3.5, 5.0))), camera, grid)
        if hz is not None:
            hazards.append(hz)
    for _ in range(int(rng.integers(1, 4))):  # irrelevant pedestrians on far sidewalks
        x = float(rng.uniform(10.0, 50.0))
        y = float(_path_y(np.array([x]), command, dist, cfg)[0] + rng.choice([-1.0, 1.0]) * rng.uniform(9.0, 16.0))
        hz = _make_hazard("walker", False, (x, y, 0.9), camera, grid)
        if hz is not None:
            hazards.append(hz)
    for hz in hazards:
        _draw_hazard(img, hz, rng)
    return SyntheticFrame(frame_id=f"synthetic_s{seed}/scene{index:06d}/0000", speed=speed, command=command,
                          dist_to_command=dist, image=img, hazards=hazards)


def frame_to_canvas_tensor(image: np.ndarray):
    """uint8 RGB ``[H, W, 3]`` -> ImageNet-normalised ``[1, 3, H, W]`` float tensor."""
    import torch

    from drivesplit.policy.budget_policy import IMAGENET_MEAN, IMAGENET_STD

    x = torch.from_numpy(image).float().permute(2, 0, 1)[None] / 255.0
    mean = torch.tensor(IMAGENET_MEAN).reshape(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).reshape(1, 3, 1, 1)
    return (x - mean) / std


def hazard_arrays(frames: List[SyntheticFrame], n_regions: int) -> Dict[str, np.ndarray]:
    """Flatten hazards for vectorised scoring: frame index, coverage, relevance, class, area."""
    idx, cov, rel, cls, area = [], [], [], [], []
    for i, f in enumerate(frames):
        for hz in f.hazards:
            idx.append(i)
            cov.append(hz.coverage)
            rel.append(hz.relevant)
            cls.append(hz.cls)
            area.append(hz.area_px)
    return {
        "frame": np.asarray(idx, dtype=np.int64),
        "coverage": np.asarray(cov, dtype=np.float64).reshape(-1, n_regions),
        "relevant": np.asarray(rel, dtype=bool),
        "cls": np.asarray(cls),
        "area_px": np.asarray(area, dtype=np.float64),
    }
