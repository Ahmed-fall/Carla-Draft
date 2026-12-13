"""Integrated DriveSPLIT Vision Module (M2 Patchifier + M3 Kinematic Corridor + M4 Area Log-Bias).

Registered as `vision.method: "drivesplit"` in `config.yaml` so Member 1 (CARLA)
and Member 5 (Causal Harness) can evaluate the full integrated system with one flag.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from drivesplit.calibration.area_log_bias import compute_area_log_bias
from drivesplit.interfaces import VisionOutput
from drivesplit.policy.corridor_projector import CorridorConfig, project_stopping_corridor_tensor
from drivesplit.registry import register_vision_module
from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision


@register_vision_module("drivesplit")
class DriveSPLITVision(MultiScaleSplitVision):
    """Full DriveSPLIT vision module combining M2 + M3 + M4."""

    method_name = "drivesplit"

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        c_cfg = self.cfg.get("policy", {}).get("corridor", {})
        self.corridor_cfg = CorridorConfig(
            camera_width=int(c_cfg.get("camera_width", 1024)),
            camera_height=int(c_cfg.get("camera_height", 512)),
            fov_deg=float(c_cfg.get("fov_deg", 110.0)),
            cam_pos_xyz=tuple(c_cfg.get("cam_pos_xyz", (1.3, 0.0, 2.3))),
            lane_half_width_m=float(c_cfg.get("lane_half_width_m", 1.75)),
            reaction_time_s=float(c_cfg.get("reaction_time_s", 1.5)),
            max_decel_mps2=float(c_cfg.get("max_decel_mps2", 6.0)),
        )
        self.use_area_log_bias = bool(
            self.cfg.get("vision", {}).get("use_area_log_bias", True)
        )

    def forward(
        self,
        images: Any,
        ego_state: Optional[Any],
        target_points: Optional[Any],
        rho: float = 0.50,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        if images.ndim == 5:
            h, w = images.shape[-2], images.shape[-1] * images.shape[1]
        else:
            h, w = images.shape[-2], images.shape[-1]
        grid_hw = (max(1, (h + 27) // 28), max(1, (w + 27) // 28))

        corridor_mask = project_stopping_corridor_tensor(
            ego_state=ego_state,
            target_points=target_points,
            grid_hw=grid_hw,
            cfg=self.corridor_cfg,
        )
        tokens, area_k, aux_timing = super().forward(
            images=images,
            ego_state=ego_state,
            target_points=target_points,
            rho=rho,
            corridor_mask=corridor_mask,
        )
        aux_timing["method"] = self.method_name
        aux_timing["corridor_mask"] = corridor_mask
        if self.use_area_log_bias:
            aux_timing["area_log_bias"] = compute_area_log_bias(area_k)
        return VisionOutput(tokens=tokens, area_k=area_k, aux_timing=aux_timing)
