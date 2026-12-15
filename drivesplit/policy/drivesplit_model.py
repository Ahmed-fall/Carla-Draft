"""Integrated DriveSPLIT Vision Modules (Command-Aware DriveSPLIT & Route-Only SPLIT Ablation).

Registered in `drivesplit.registry`:
  - `drivesplit`: Full Command-Aware DriveSPLIT (M2 patchifier + M3 vision-only
    `(rho, v_ego, command)` spatial prior + optional M4 Patch-Area Log-Bias ablation).
  - `split_route_only`: Phase 2 ablation row — ignores navigation command at the
    splitter (masks command to VOID) to quantify the exact gain of command-aware splitting.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from drivesplit.calibration.area_log_bias import compute_area_log_bias
from drivesplit.interfaces import NavigationCommand, VisionOutput
from drivesplit.policy.spatial_prior import SpatialPriorConfig, build_spatial_prior_tensor
from drivesplit.registry import register_vision_module
from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision


@register_vision_module("drivesplit")
class DriveSPLITVision(MultiScaleSplitVision):
    """Full Command-Aware DriveSPLIT vision module (strictly vision-only, no HD-map leakage)."""

    method_name = "drivesplit"

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        p_cfg = self.cfg.get("policy", {}).get("spatial_prior", {})
        self.spatial_prior_cfg = SpatialPriorConfig(
            horizon_v_frac=float(p_cfg.get("horizon_v_frac", 0.45)),
            max_speed_mps=float(p_cfg.get("max_speed_mps", 30.0)),
            lateral_shift_frac=float(p_cfg.get("lateral_shift_frac", 0.24)),
            lane_change_shift_frac=float(p_cfg.get("lane_change_shift_frac", 0.16)),
            sigma_u=float(p_cfg.get("sigma_u", 0.22)),
            sigma_v=float(p_cfg.get("sigma_v", 0.20)),
        )
        v_cfg = self.cfg.get("vision", {})
        self.use_command_conditioning = bool(v_cfg.get("use_command_conditioning", True))
        self.use_area_log_bias = bool(v_cfg.get("use_area_log_bias", False))

    def forward(
        self,
        images: Any,
        ego_state: Optional[Any],
        command: Optional[Any],
        rho: float = 0.50,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        if images.ndim == 5:
            h, w = images.shape[-2], images.shape[-1] * images.shape[1]
        else:
            h, w = images.shape[-2], images.shape[-1]
        grid_hw = (max(1, (h + 27) // 28), max(1, (w + 27) // 28))

        effective_command = command if self.use_command_conditioning else None
        spatial_prior = build_spatial_prior_tensor(
            ego_state=ego_state,
            command=effective_command,
            grid_hw=grid_hw,
            cfg=self.spatial_prior_cfg,
        )
        tokens, area_k, aux_timing = super().forward(
            images=images,
            ego_state=ego_state,
            command=effective_command,
            rho=rho,
            spatial_prior=spatial_prior,
        )
        aux_timing["method"] = self.method_name
        aux_timing["command_aware"] = self.use_command_conditioning
        aux_timing["spatial_prior"] = spatial_prior
        if self.use_area_log_bias:
            aux_timing["area_log_bias"] = compute_area_log_bias(area_k)
        return VisionOutput(tokens=tokens, area_k=area_k, aux_timing=aux_timing)


@register_vision_module("split_route_only")
class RouteOnlySplitVision(DriveSPLITVision):
    """Phase 2 Controlled Ablation Row: Route-Only SPLIT (command conditioning masked out)."""

    method_name = "split_route_only"

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(cfg)
        self.use_command_conditioning = False

    def forward(
        self,
        images: Any,
        ego_state: Optional[Any],
        command: Optional[Any],
        rho: float = 0.50,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        _ = (command, NavigationCommand.VOID)
        tokens, area_k, aux = super().forward(
            images=images,
            ego_state=ego_state,
            command=None,
            rho=rho,
        )
        aux["method"] = self.method_name
        aux["command_aware"] = False
        return VisionOutput(tokens=tokens, area_k=area_k, aux_timing=aux)
