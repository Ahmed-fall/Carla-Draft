"""Member 3: Vision-Only Spatial Prior from Ego Speed and Navigation Command.

Strictly vision-only at inference: builds a 2D image-plane spatial relevance
prior `[H_grid, W_grid]` purely from `(v_ego, command)` — ZERO HD-map exit
projection or GPS waypoint leakage.

At junctions, LEFT / RIGHT / CHANGE_LANE_* commands shift fine-token prior mass
toward the commanded side of the camera image while `v_ego` adjusts vertical
lookahead near the horizon band.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from drivesplit.interfaces import NavigationCommand


@dataclass
class SpatialPriorConfig:
    horizon_v_frac: float = 0.45
    max_speed_mps: float = 30.0
    lateral_shift_frac: float = 0.24
    lane_change_shift_frac: float = 0.16
    sigma_u: float = 0.22
    sigma_v: float = 0.20


def _command_horizontal_center(command_id: int, cfg: SpatialPriorConfig) -> float:
    """Map discrete CARLA RoadOption command to normalized image horizontal center u in [0, 1]."""
    cmd = int(command_id)
    if cmd == int(NavigationCommand.LEFT):
        return 0.5 - cfg.lateral_shift_frac
    if cmd == int(NavigationCommand.RIGHT):
        return 0.5 + cfg.lateral_shift_frac
    if cmd == int(NavigationCommand.CHANGE_LANE_LEFT):
        return 0.5 - cfg.lane_change_shift_frac
    if cmd == int(NavigationCommand.CHANGE_LANE_RIGHT):
        return 0.5 + cfg.lane_change_shift_frac
    # STRAIGHT, LANE_FOLLOW, VOID -> center corridor
    return 0.5


def _speed_vertical_center(v_ego_mps: float, cfg: SpatialPriorConfig) -> float:
    """Higher speed shifts gaze closer to the image horizon; lower speed looks closer to ego hood."""
    speed_norm = max(0.0, min(1.0, float(v_ego_mps) / max(cfg.max_speed_mps, 1e-3)))
    # v=0 is top of image, v=1 is bottom; at high speed look near horizon_v_frac, at low speed lower down
    return cfg.horizon_v_frac + (1.0 - speed_norm) * 0.22


def build_vision_only_spatial_prior(
    v_ego_mps: float,
    command_id: int,
    grid_hw: Tuple[int, int] = (16, 16),
    cfg: Optional[SpatialPriorConfig] = None,
) -> List[List[float]]:
    """Compute a normalized `[H_grid][W_grid]` spatial prior in `[0, 1]` from `(v_ego, command)`."""
    scfg = cfg or SpatialPriorConfig()
    h_grid, w_grid = grid_hw
    u_c = _command_horizontal_center(command_id, scfg)
    v_c = _speed_vertical_center(v_ego_mps, scfg)

    # Also keep a secondary forward-road / traffic-light band near horizon center
    prior: List[List[float]] = []
    for gy in range(h_grid):
        v = (gy + 0.5) / float(h_grid)
        row: List[float] = []
        for gx in range(w_grid):
            u = (gx + 0.5) / float(w_grid)
            du = (u - u_c) / scfg.sigma_u
            dv = (v - v_c) / scfg.sigma_v
            cmd_blob = math.exp(-0.5 * (du * du + dv * dv))

            # Mild central forward hazard awareness (traffic lights / crossing pedestrians)
            du_fwd = (u - 0.5) / (scfg.sigma_u * 1.15)
            dv_fwd = (v - scfg.horizon_v_frac) / (scfg.sigma_v * 0.9)
            fwd_blob = 0.35 * math.exp(-0.5 * (du_fwd * du_fwd + dv_fwd * dv_fwd))

            row.append(min(1.0, max(cmd_blob, fwd_blob)))
        prior.append(row)
    return prior


def build_spatial_prior_tensor(
    ego_state: Optional[Any],
    command: Optional[Any],
    grid_hw: Tuple[int, int],
    cfg: Optional[SpatialPriorConfig] = None,
) -> Any:
    """Batched PyTorch wrapper returning `[B, H_grid, W_grid]` float tensor."""
    import torch  # type: ignore

    if ego_state is not None:
        bsz = int(ego_state.shape[0])
        device = ego_state.device
    elif command is not None and isinstance(command, torch.Tensor):
        bsz = int(command.shape[0])
        device = command.device
    else:
        bsz = 1
        device = torch.device("cpu")

    priors = []
    for b in range(bsz):
        v = float(ego_state[b, 0].item()) if ego_state is not None else 5.0
        if command is None:
            cmd_id = int(NavigationCommand.LANE_FOLLOW)
        elif isinstance(command, torch.Tensor) and command.ndim == 1:
            cmd_id = int(command[b].item())
        elif isinstance(command, (list, tuple)):
            cmd_id = int(command[b])
        else:
            cmd_id = int(NavigationCommand.LANE_FOLLOW)
        priors.append(build_vision_only_spatial_prior(v, cmd_id, grid_hw=grid_hw, cfg=cfg))

    return torch.tensor(priors, dtype=torch.float32, device=device)
