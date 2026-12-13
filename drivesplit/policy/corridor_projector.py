"""Member 3: 3D-to-2D Kinematic Stopping-Corridor Projector.

Projects ego speed `v_ego` and GPS target points `TP` (ego-frame x forward, y right/left)
into a 2D stopping-corridor relevance mask on the front camera patch grid.

Phase 0 output for Member 3. Works in pure Python (lists) or PyTorch tensors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple


@dataclass
class CorridorConfig:
    camera_width: int = 1024
    camera_height: int = 512
    fov_deg: float = 110.0
    cam_pos_xyz: Tuple[float, float, float] = (1.3, 0.0, 2.3)
    lane_half_width_m: float = 1.75
    reaction_time_s: float = 1.5
    max_decel_mps2: float = 6.0
    min_lookahead_m: float = 8.0
    max_lookahead_m: float = 60.0

    @property
    def focal_length_px(self) -> float:
        return self.camera_width / (2.0 * math.tan(math.radians(self.fov_deg) / 2.0))


def compute_stopping_lookahead_m(v_ego_mps: float, cfg: CorridorConfig) -> float:
    """Physics stopping distance d_stop = v * t_react + v^2 / (2 * a_max), clamped."""
    v = max(0.0, float(v_ego_mps))
    d_stop = v * cfg.reaction_time_s + (v * v) / (2.0 * max(cfg.max_decel_mps2, 1e-3))
    return max(cfg.min_lookahead_m, min(cfg.max_lookahead_m, d_stop))


def _project_point_ego_to_uv(
    x_ego: float,
    y_ego: float,
    z_ego: float,
    cfg: CorridorConfig,
) -> Optional[Tuple[float, float]]:
    """Project an ego-frame 3D point (x=forward, y=right, z=up) to image pixel (u, v)."""
    depth = x_ego - cfg.cam_pos_xyz[0]
    if depth <= 0.5:
        return None
    f = cfg.focal_length_px
    cx = cfg.camera_width * 0.5
    cy = cfg.camera_height * 0.5
    u = cx + f * ((y_ego - cfg.cam_pos_xyz[1]) / depth)
    v = cy - f * ((z_ego - cfg.cam_pos_xyz[2]) / depth)
    return u, v


def project_stopping_corridor(
    v_ego_mps: float,
    target_points_xy: Optional[Sequence[Tuple[float, float]]],
    grid_hw: Tuple[int, int] = (16, 16),
    cfg: Optional[CorridorConfig] = None,
) -> List[List[float]]:
    """Project ego stopping corridor onto a 2D coarse-patch grid `[H_grid, W_grid]` in `[0, 1]`.

    Args:
        v_ego_mps: Current ego speed in m/s.
        target_points_xy: Sequence of `(x_forward_m, y_lateral_m)` target points in ego frame.
        grid_hw: `(H_grid, W_grid)` coarse patch grid dimensions.
        cfg: Camera intrinsics/extrinsics & stopping distance parameters.

    Returns:
        2D list `[H_grid][W_grid]` with values in `[0.0, 1.0]` indicating corridor coverage.
    """
    ccfg = cfg or CorridorConfig()
    h_grid, w_grid = grid_hw
    mask = [[0.0 for _ in range(w_grid)] for _ in range(h_grid)]

    lookahead = compute_stopping_lookahead_m(v_ego_mps, ccfg)

    # Estimate lateral target slope from nearest forward target point
    lat_slope = 0.0
    if target_points_xy:
        for tx, ty in target_points_xy:
            if float(tx) > 1.0:
                lat_slope = max(-0.6, min(0.6, float(ty) / float(tx)))
                break

    # Sample longitudinal stations along the stopping corridor and project left/right lane edges
    num_steps = 24
    for s_idx in range(1, num_steps + 1):
        frac = s_idx / float(num_steps)
        x_m = ccfg.cam_pos_xyz[0] + 1.0 + frac * lookahead
        y_center = lat_slope * x_m
        # Project ground plane (z=0) and obstacle-height band (z=1.5m) across lane width
        for z_m in (0.0, 0.8, 1.6):
            left_uv = _project_point_ego_to_uv(x_m, y_center - ccfg.lane_half_width_m, z_m, ccfg)
            right_uv = _project_point_ego_to_uv(x_m, y_center + ccfg.lane_half_width_m, z_m, ccfg)
            if left_uv is None or right_uv is None:
                continue
            u_min, u_max = sorted((left_uv[0], right_uv[0]))
            v_px = 0.5 * (left_uv[1] + right_uv[1])
            if v_px < 0 or v_px >= ccfg.camera_height:
                continue
            gy = min(h_grid - 1, max(0, int((v_px / ccfg.camera_height) * h_grid)))
            gx_start = max(0, int((u_min / ccfg.camera_width) * w_grid))
            gx_end = min(w_grid - 1, int((u_max / ccfg.camera_width) * w_grid))
            weight = 1.0 - 0.35 * frac  # Slightly higher weight closer to ego vehicle
            for gx in range(gx_start, gx_end + 1):
                if weight > mask[gy][gx]:
                    mask[gy][gx] = weight

    return mask


def project_stopping_corridor_tensor(
    ego_state: Any,
    target_points: Any,
    grid_hw: Tuple[int, int],
    cfg: Optional[CorridorConfig] = None,
) -> Any:
    """Batched PyTorch wrapper returning `[B, H_grid, W_grid]` float tensor."""
    import torch  # type: ignore

    bsz = ego_state.shape[0] if ego_state is not None else 1
    device = ego_state.device if ego_state is not None else torch.device("cpu")
    masks = []
    for b in range(bsz):
        v = float(ego_state[b, 0].item()) if ego_state is not None else 5.0
        tps: Optional[List[Tuple[float, float]]] = None
        if target_points is not None:
            tp_b = target_points[b]
            tps = [(float(tp_b[k, 0].item()), float(tp_b[k, 1].item())) for k in range(tp_b.shape[0])]
        masks.append(project_stopping_corridor(v, tps, grid_hw=grid_hw, cfg=cfg))
    return torch.tensor(masks, dtype=torch.float32, device=device)
