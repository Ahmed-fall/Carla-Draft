"""Member 3: vision-only spatial prior from ego speed and the navigation command.

Updated plan, M3 work item (1): "a vision-only spatial prior from ego speed v_ego and command
direction (no HD-map exit projection at inference)". The prior only uses what SimLingo itself reads
from its prompt in ``route_as="command"`` mode (speed, command, and the distance-to-command that
SimLingo writes as ``int(|target point|)``; ``dataset_base.get_navigational_conditioning``). No map,
lane graph or exit geometry is used: turns are drawn with a generic radius, "follow the road" is a
straight corridor whose width grows with distance to cover unknown curvature.

Construction (design.md D.2):

1. Look-ahead ``L = clip(v * t_react + v^2 / (2 a_max) + margin, L_min, L_max)``; for a turn or
   straight-at-junction command the junction and the exit (``dist + exit_len``) are always covered.
2. A centre path in the ego ground plane per command: straight (3, 4), straight then a quarter arc
   of radius ``R`` to the left (1) or right (2), or a smooth one-lane shift left (5) or right (6)
   while the current lane stays covered.
3. Around the path: a lateral band ``+- w(s)`` at obstacle heights (ground to 2 m), plus a raised
   band (3-6 m) where traffic lights hang; junction commands add a cross-traffic band.
4. Points are projected with SimLingo's camera (``geometry.CameraModel``) and rasterised onto the
   region grid with a weight that falls off with path distance; the result is dilated by one cell
   (half weight) and scaled to max 1.

CARLA ego frame: x forward, y right, so "left" is y < 0.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from drivesplit.policy.geometry import DEFAULT_CAMERA, SIMLINGO_GRID, CameraModel, RegionGrid

# SimLingo navigation commands (CARLA RoadOption ids; dataset_base.py L505-512).
CMD_LEFT, CMD_RIGHT, CMD_STRAIGHT, CMD_FOLLOW, CMD_LANE_LEFT, CMD_LANE_RIGHT = 1, 2, 3, 4, 5, 6
VALID_COMMANDS = (1, 2, 3, 4, 5, 6)
NUM_COMMAND_IDS = 7  # 0 = unknown / not given, 1..6 as above


def command_id(command: Any) -> int:
    """Map a command to ``0..6``; anything outside SimLingo's set (None, -1, VOID) becomes 0."""
    try:
        c = int(command)
    except (TypeError, ValueError):
        return 0
    return c if c in VALID_COMMANDS else 0


@dataclass(frozen=True)
class CommandPriorConfig:
    reaction_time_s: float = 1.5
    max_decel_mps2: float = 6.0
    margin_m: float = 5.0
    min_lookahead_m: float = 12.0
    max_lookahead_m: float = 60.0
    start_m: float = 3.0
    step_m: float = 1.0
    lane_half_width_m: float = 1.75
    cone_growth: float = 0.04  # extra half-width per metre ahead (unknown road curvature)
    turn_radius_m: float = 9.0
    exit_len_m: float = 15.0
    default_junction_m: float = 20.0  # used when a junction command comes without a distance
    lane_width_m: float = 3.5
    lane_change_len_m: float = 25.0
    current_lane_weight: float = 0.7  # during a lane change
    cross_traffic_weight: float = 0.6
    cross_traffic_half_len_m: float = 12.0
    obstacle_heights_m: Tuple[float, ...] = (0.0, 1.0, 2.0)
    light_heights_m: Tuple[float, ...] = (3.0, 4.5, 6.0)
    light_weight: float = 0.5
    light_min_m: float = 12.0  # lights closer than this sit above the cropped image anyway
    light_lateral_extra_m: float = 3.0
    far_weight: float = 0.5  # weight at the end of the path (1 at the start)
    lateral_samples: int = 7
    dilate_weight: float = 0.5

    @classmethod
    def from_cfg(cls, cfg: Optional[dict]) -> "CommandPriorConfig":
        if not cfg:
            return cls()
        known = {k: v for k, v in cfg.items() if k in cls.__dataclass_fields__}
        for key in ("obstacle_heights_m", "light_heights_m"):
            if key in known:
                known[key] = tuple(float(x) for x in known[key])
        return cls(**known)

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_PRIOR_CFG = CommandPriorConfig()


def stopping_lookahead_m(v_mps: float, cfg: CommandPriorConfig) -> float:
    v = max(0.0, float(v_mps))
    d = v * cfg.reaction_time_s + v * v / (2.0 * max(cfg.max_decel_mps2, 1e-3)) + cfg.margin_m
    return float(np.clip(d, cfg.min_lookahead_m, cfg.max_lookahead_m))


# ----------------------------------------------------------------------------- centre paths
def _straight(s0: float, s1: float, step: float, y: float = 0.0) -> np.ndarray:
    s = np.arange(s0, s1 + 1e-9, step)
    return np.stack([s, np.full_like(s, y)], axis=-1)


def _turn_path(dist: float, side: float, cfg: CommandPriorConfig) -> np.ndarray:
    """Straight to the junction, quarter arc of radius R, then the exit (side -1 left, +1 right)."""
    d = max(cfg.start_m, float(dist))
    pre = _straight(cfg.start_m, d, cfg.step_m)
    r = cfg.turn_radius_m
    n_arc = max(4, int(np.ceil(0.5 * np.pi * r / cfg.step_m)))
    phi = np.linspace(0.0, 0.5 * np.pi, n_arc)
    arc = np.stack([d + r * np.sin(phi), side * r * (1.0 - np.cos(phi))], axis=-1)
    n_exit = max(2, int(np.ceil(cfg.exit_len_m / cfg.step_m)))
    e = np.linspace(cfg.step_m, cfg.exit_len_m, n_exit)
    exit_ = np.stack([np.full_like(e, d + r), side * (r + e)], axis=-1)
    return np.concatenate([pre, arc, exit_], axis=0)


def _lane_change_path(side: float, length: float, cfg: CommandPriorConfig) -> np.ndarray:
    s = np.arange(cfg.start_m, length + 1e-9, cfg.step_m)
    a, b = cfg.start_m + 2.0, cfg.start_m + 2.0 + cfg.lane_change_len_m
    t = np.clip((s - a) / (b - a), 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    return np.stack([s, side * cfg.lane_width_m * smooth], axis=-1)


def _polyline(points: Sequence[Tuple[float, float]], end_m: float, cfg: CommandPriorConfig) -> np.ndarray:
    """Resample the polyline start -> points (extended straight to ``end_m`` of arc length)."""
    pts = [(cfg.start_m, 0.0)] + [(float(x), float(y)) for x, y in points if float(x) > cfg.start_m]
    if len(pts) == 1:
        return _straight(cfg.start_m, end_m, cfg.step_m)
    pts_arr = np.asarray(pts, dtype=np.float64)
    seg = np.diff(pts_arr, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    keep = seg_len > 1e-6
    pts_arr = np.concatenate([pts_arr[:1], pts_arr[1:][keep]], axis=0)
    seg, seg_len = seg[keep], seg_len[keep]
    total = float(seg_len.sum())
    if total < end_m and len(seg):  # extend along the last direction
        direction = seg[-1] / seg_len[-1]
        pts_arr = np.concatenate([pts_arr, pts_arr[-1:] + direction * (end_m - total)], axis=0)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts_arr, axis=0), axis=1))])
    s = np.arange(0.0, min(end_m, cum[-1]) + 1e-9, cfg.step_m)
    return np.stack([np.interp(s, cum, pts_arr[:, 0]), np.interp(s, cum, pts_arr[:, 1])], axis=-1)


def _normals(path: np.ndarray) -> np.ndarray:
    tang = np.gradient(path, axis=0) if len(path) > 1 else np.array([[1.0, 0.0]])
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    return np.stack([-tang[:, 1], tang[:, 0]], axis=-1)  # rotate +90 deg in (x, y)


# ----------------------------------------------------------------------------- rasterisation
def _rasterise(out: np.ndarray, path: np.ndarray, weight_scale: float, heights: Sequence[float],
               half_width: np.ndarray, grid: RegionGrid, camera: CameraModel, cfg: CommandPriorConfig) -> None:
    if len(path) == 0:
        return
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    w_path = weight_scale * (1.0 - (1.0 - cfg.far_weight) * s / max(s[-1], 1e-9))
    normals = _normals(path)
    lat = np.linspace(-1.0, 1.0, cfg.lateral_samples)
    xy = path[:, None, :] + lat[None, :, None] * half_width[:, None, None] * normals[:, None, :]
    pts = np.concatenate([
        np.concatenate([xy, np.full(xy.shape[:2] + (1,), float(z))], axis=-1) for z in heights
    ], axis=1)  # [n_path, n_lat * n_h, 3]
    weights = np.repeat(w_path[:, None], pts.shape[1], axis=1)
    un, vn, valid = camera.project(pts.reshape(-1, 3))
    if not np.any(valid):
        return
    cells = grid.cell_of(un[valid], vn[valid])
    np.maximum.at(out, cells, weights.reshape(-1)[valid])


def _dilate(prior: np.ndarray, grid: RegionGrid, weight: float) -> np.ndarray:
    if weight <= 0.0:
        return prior
    img = prior.reshape(grid.rows, grid.cols)
    pad = np.pad(img, 1, mode="constant")
    neigh = np.max(np.stack([pad[1 + dr: 1 + dr + grid.rows, 1 + dc: 1 + dc + grid.cols]
                             for dr in (-1, 0, 1) for dc in (-1, 0, 1)]), axis=0)
    return np.maximum(img, weight * neigh).reshape(-1)


def _finish(out: np.ndarray, grid: RegionGrid, cfg: CommandPriorConfig) -> np.ndarray:
    out = _dilate(out, grid, cfg.dilate_weight)
    peak = float(out.max())
    return (out / peak).astype(np.float32) if peak > 0 else out.astype(np.float32)


def _paths_for_command(v_mps: float, command: int, dist_m: Optional[float],
                       cfg: CommandPriorConfig) -> Tuple[list, Optional[float]]:
    """[(path, weight, cone)] for one command, and the junction distance used (None if no junction)."""
    look = stopping_lookahead_m(v_mps, cfg)
    cmd = command_id(command)
    junction = None
    if cmd in (CMD_LEFT, CMD_RIGHT, CMD_STRAIGHT):
        junction = float(dist_m) if dist_m is not None and np.isfinite(dist_m) else cfg.default_junction_m
        junction = max(cfg.start_m, junction)
        if junction > cfg.max_lookahead_m:  # junction too far to matter yet: plain corridor
            junction = None
    if cmd in (CMD_LEFT, CMD_RIGHT) and junction is not None:
        side = -1.0 if cmd == CMD_LEFT else 1.0
        return [(_turn_path(junction, side, cfg), 1.0, False)], junction
    if cmd in (CMD_LANE_LEFT, CMD_LANE_RIGHT):
        side = -1.0 if cmd == CMD_LANE_LEFT else 1.0
        length = max(look, cfg.start_m + 2.0 + cfg.lane_change_len_m + 5.0)
        return [(_lane_change_path(side, length, cfg), 1.0, False),
                (_straight(cfg.start_m, look, cfg.step_m), cfg.current_lane_weight, False)], None
    end = look if junction is None else max(look, junction + cfg.exit_len_m)
    return [(_straight(cfg.start_m, end, cfg.step_m), 1.0, True)], junction


def _prior_from_paths(paths: list, junction: Optional[float], grid: RegionGrid,
                      camera: CameraModel, cfg: CommandPriorConfig) -> np.ndarray:
    out = np.zeros(grid.n_regions, dtype=np.float64)
    for path, w, cone in paths:
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        half = cfg.lane_half_width_m + (cfg.cone_growth * (s + cfg.start_m) if cone else 0.0)
        half = np.broadcast_to(half, s.shape).astype(np.float64)
        _rasterise(out, path, w, cfg.obstacle_heights_m, half, grid, camera, cfg)
        far = (s + cfg.start_m) >= cfg.light_min_m
        if np.any(far):
            _rasterise(out, path[far], w * cfg.light_weight, cfg.light_heights_m,
                       half[far] + cfg.light_lateral_extra_m, grid, camera, cfg)
    if junction is not None and cfg.cross_traffic_weight > 0:
        y = np.arange(-cfg.cross_traffic_half_len_m, cfg.cross_traffic_half_len_m + 1e-9, cfg.step_m)
        cross = np.stack([np.full_like(y, junction), y], axis=-1)
        half = np.full(len(cross), cfg.lane_half_width_m)
        # the band runs across the road: rasterise it along y with its own normals (x direction)
        _rasterise(out, cross, cfg.cross_traffic_weight, cfg.obstacle_heights_m, half, grid, camera, cfg)
    return _finish(out, grid, cfg)


@lru_cache(maxsize=8192)
def _command_prior_cached(v_dm: int, command: int, dist_m: Optional[int], grid: RegionGrid,
                          camera: CameraModel, cfg: CommandPriorConfig) -> Tuple[float, ...]:
    paths, junction = _paths_for_command(v_dm / 10.0, command, dist_m, cfg)
    return tuple(_prior_from_paths(paths, junction, grid, camera, cfg).tolist())


def build_command_prior(v_mps: float, command: Any, dist_to_command_m: Optional[float] = None, *,
                        grid: RegionGrid = SIMLINGO_GRID, camera: CameraModel = DEFAULT_CAMERA,
                        cfg: CommandPriorConfig = DEFAULT_PRIOR_CFG) -> np.ndarray:
    """Prior ``[n_regions]`` in ``[0, 1]`` (row-major over ``grid``).

    Speed is quantised to 0.1 m/s (the resolution SimLingo writes in its prompt) and the distance
    to whole metres (``int(|tp|)``, as in the prompt), so results are cached.
    """
    v_dm = int(round(max(0.0, float(v_mps)) * 10.0))
    dist = None if dist_to_command_m is None or not np.isfinite(dist_to_command_m) else int(dist_to_command_m)
    return np.asarray(_command_prior_cached(v_dm, command_id(command), dist, grid, camera, cfg), dtype=np.float32)


def build_route_prior(v_mps: float, target_points: Optional[Sequence[Tuple[float, float]]], *,
                      grid: RegionGrid = SIMLINGO_GRID, camera: CameraModel = DEFAULT_CAMERA,
                      cfg: CommandPriorConfig = DEFAULT_PRIOR_CFG) -> np.ndarray:
    """Route-only prior (Phase-2 ablation): the same corridor steered through the target points.

    Target points come from the route planner (GPS), as in SimLingo's ``target_point`` mode; this is
    the "route-only splitter" the plan compares the command-aware splitter against.
    """
    look = stopping_lookahead_m(v_mps, cfg)
    tps = [] if target_points is None else [(float(p[0]), float(p[1])) for p in target_points]
    end = max([look] + [float(np.hypot(x, y)) + 5.0 for x, y in tps if x > cfg.start_m])
    end = min(end, cfg.max_lookahead_m + cfg.exit_len_m)
    path = _polyline(tps, end, cfg)
    return _prior_from_paths([(path, 1.0, True)], None, grid, camera, cfg)


def dist_to_command_from_target(target_point: Optional[Sequence[float]]) -> Optional[float]:
    """SimLingo's prompt distance: ``int(np.linalg.norm(target_point))`` (dataset_base.py L503-504)."""
    if target_point is None:
        return None
    return float(int(np.linalg.norm(np.asarray(target_point, dtype=np.float64)[:2])))


def command_prior_tensor(speed: Any, command: Any, dist_to_command: Any = None, *,
                         grid: RegionGrid = SIMLINGO_GRID, camera: CameraModel = DEFAULT_CAMERA,
                         cfg: CommandPriorConfig = DEFAULT_PRIOR_CFG) -> Any:
    """Batched torch wrapper: ``speed [B]``, ``command [B]``, ``dist [B]`` (or None) -> ``[B, N]``."""
    import torch

    sp = torch.as_tensor(speed).detach().reshape(-1).cpu().tolist()
    cm = torch.as_tensor(command).detach().reshape(-1).cpu().tolist()
    if dist_to_command is None:
        ds = [None] * len(sp)
    else:
        ds = [None if (d is None or not np.isfinite(d) or d < 0) else d
              for d in torch.as_tensor(dist_to_command, dtype=torch.float64).reshape(-1).cpu().tolist()]
    if not (len(sp) == len(cm) == len(ds)):
        raise ValueError(f"batch mismatch: speed {len(sp)}, command {len(cm)}, dist {len(ds)}")
    rows = [build_command_prior(v, c, d, grid=grid, camera=camera, cfg=cfg) for v, c, d in zip(sp, cm, ds)]
    return torch.as_tensor(np.stack(rows), dtype=torch.float32)


def route_prior_tensor(speed: Any, target_points: Any, *, grid: RegionGrid = SIMLINGO_GRID,
                       camera: CameraModel = DEFAULT_CAMERA, cfg: CommandPriorConfig = DEFAULT_PRIOR_CFG) -> Any:
    """Batched route-only prior: ``speed [B]``, ``target_points [B, K, 2]`` -> ``[B, N]``."""
    import torch

    sp = torch.as_tensor(speed).detach().reshape(-1).cpu().tolist()
    rows = []
    for b, v in enumerate(sp):
        tps = None if target_points is None else torch.as_tensor(target_points[b]).reshape(-1, 2).cpu().tolist()
        rows.append(build_route_prior(v, tps, grid=grid, camera=camera, cfg=cfg))
    return torch.as_tensor(np.stack(rows), dtype=torch.float32)
