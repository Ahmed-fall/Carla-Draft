"""Member 3: route-only stopping corridor (target-point steered), kept for the Phase-2 ablation.

The updated plan makes the splitter command-aware and vision-only (``command_prior.py``). This
module keeps the original route-only corridor (ego speed + GPS target points) as the
"route-only SPLIT" ablation row, and keeps its public API (``CorridorConfig``,
``compute_stopping_lookahead_m``, ``project_stopping_corridor``,
``project_stopping_corridor_tensor``) so existing callers do not change.

Corrections against the Phase-0 stub (design.md D.1): the camera now sits where SimLingo mounts it,
``(-1.5, 0.0, 2.0)`` m (``team_code/config_simlingo.py`` L55), not ``(1.3, 0.0, 2.3)`` (a TransFuser
rig), and the mask is computed on the image SimLingo actually sees, after its bottom crop to 359 of
512 rows. The rasterisation is shared with the command prior (``command_prior.build_route_prior``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

from drivesplit.policy.command_prior import CommandPriorConfig, build_route_prior
from drivesplit.policy.geometry import (
    SIMLINGO_CAMERA_XYZ,
    SIMLINGO_FOV_DEG,
    SIMLINGO_IMAGE_WH,
    CameraModel,
    RegionGrid,
)


@dataclass
class CorridorConfig:
    camera_width: int = SIMLINGO_IMAGE_WH[0]
    camera_height: int = SIMLINGO_IMAGE_WH[1]
    fov_deg: float = SIMLINGO_FOV_DEG
    cam_pos_xyz: Tuple[float, float, float] = SIMLINGO_CAMERA_XYZ
    lane_half_width_m: float = 1.75
    reaction_time_s: float = 1.5
    max_decel_mps2: float = 6.0
    min_lookahead_m: float = 8.0
    max_lookahead_m: float = 60.0
    crop_height: Optional[int] = None  # None -> SimLingo's bonnet crop (359 of 512 rows)

    @property
    def focal_length_px(self) -> float:
        return self.camera_width / (2.0 * math.tan(math.radians(self.fov_deg) / 2.0))

    def camera(self) -> CameraModel:
        return CameraModel(width=int(self.camera_width), height=int(self.camera_height), fov_deg=float(self.fov_deg),
                           cam_xyz=tuple(float(c) for c in self.cam_pos_xyz), crop_height=self.crop_height)

    def prior_config(self) -> CommandPriorConfig:
        return CommandPriorConfig(reaction_time_s=self.reaction_time_s, max_decel_mps2=self.max_decel_mps2,
                                  min_lookahead_m=self.min_lookahead_m, max_lookahead_m=self.max_lookahead_m,
                                  lane_half_width_m=self.lane_half_width_m, margin_m=0.0)


def compute_stopping_lookahead_m(v_ego_mps: float, cfg: CorridorConfig) -> float:
    """Physics stopping distance d_stop = v * t_react + v^2 / (2 * a_max), clamped."""
    v = max(0.0, float(v_ego_mps))
    d_stop = v * cfg.reaction_time_s + (v * v) / (2.0 * max(cfg.max_decel_mps2, 1e-3))
    return max(cfg.min_lookahead_m, min(cfg.max_lookahead_m, d_stop))


def project_stopping_corridor(
    v_ego_mps: float,
    target_points_xy: Optional[Sequence[Tuple[float, float]]],
    grid_hw: Tuple[int, int] = (8, 16),
    cfg: Optional[CorridorConfig] = None,
) -> List[List[float]]:
    """Route-only corridor on a ``[H_grid][W_grid]`` grid over the cropped camera image, in [0, 1]."""
    ccfg = cfg or CorridorConfig()
    grid = RegionGrid(rows=int(grid_hw[0]), cols=int(grid_hw[1]), n_tiles=1)
    prior = build_route_prior(v_ego_mps, target_points_xy, grid=grid, camera=ccfg.camera(), cfg=ccfg.prior_config())
    return prior.reshape(grid.rows, grid.cols).tolist()


def project_stopping_corridor_tensor(
    ego_state: Any,
    target_points: Any,
    grid_hw: Tuple[int, int],
    cfg: Optional[CorridorConfig] = None,
) -> Any:
    """Batched PyTorch wrapper returning a ``[B, H_grid, W_grid]`` float tensor."""
    import torch  # type: ignore

    bsz = ego_state.shape[0] if ego_state is not None else (target_points.shape[0] if target_points is not None else 1)
    device = ego_state.device if ego_state is not None else torch.device("cpu")
    masks = []
    for b in range(bsz):
        v = float(ego_state[b, 0].item()) if ego_state is not None else 5.0
        tps = None
        if target_points is not None:
            tp_b = torch.as_tensor(target_points[b]).reshape(-1, 2)
            tps = [(float(x), float(y)) for x, y in tp_b.tolist()]
        masks.append(project_stopping_corridor(v, tps, grid_hw=grid_hw, cfg=cfg))
    return torch.tensor(masks, dtype=torch.float32, device=device)
