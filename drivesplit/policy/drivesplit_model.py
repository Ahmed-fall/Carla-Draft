"""Integrated DriveSPLIT vision module (M2 patchifier + M3 budget policy + M4 Log-Bias flag).

Registered as ``vision.method: "drivesplit"`` so M1 (CARLA) and M5 (causal harness) evaluate the full
system with one flag. Integration Rule 1 signature:

    forward(images, ego_state, target_points, rho) -> (tokens, area_k, aux_timing)

The third argument carries the navigation input. The updated plan names it ``command``; the shared
contract in ``interfaces.py`` still says ``target_points``, so both are accepted (design.md D.12):

* integer tensor ``[B]`` / ``[B, 1]`` or ``command=`` keyword -> SimLingo navigation command (1..6);
  ``dist_to_command=`` (metres, ``[B]``) optionally gives the distance SimLingo writes in its prompt;
* float tensor ``[B, K, 2]`` -> target points (ego frame); the distance is ``int(|tp_0|)`` and, with
  ``policy.prior_mode: route``, the route-only corridor is used instead of the command prior.

What it does: M2's 28 / 56 px embeddings -> M3 policy (M2's own ``decision_head`` wrapped with the
command / kinematic conditioning, so M2's warm-started weights are the starting point) -> keep mask
(``policy.decision_mode``: ``expected`` dynamic count, ``exact`` matched budget, ``threshold``) ->
mixed tokens in M2's quadtree order (``token_assembly``). Unlike the Phase-0 stub, the realised token
count now follows ``rho`` (the stub returned all 512 tokens for any ``rho < 1``).

``aux_timing`` adds: ``realised_rho`` per frame, ``keep_mask`` [B, N], ``split_probs`` [B, N],
``corridor_mask`` [B, rows, cols], ``m5_split_mask`` (tile-major, True = merged; M5's format),
``decision_mode``, ``prior_mode``, and ``cu_seqlens`` / ``max_seqlen`` when frames differ in length.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from drivesplit.calibration.area_log_bias import compute_area_log_bias
from drivesplit.interfaces import VisionOutput
from drivesplit.policy.budget_policy import BudgetPolicy, tiles_to_canvas
from drivesplit.policy.command_prior import (
    CommandPriorConfig,
    command_prior_tensor,
    route_prior_tensor,
)
from drivesplit.policy.corridor_projector import CorridorConfig
from drivesplit.policy.geometry import RegionGrid, canvas_to_tile_major
from drivesplit.policy.token_assembly import assemble_from_keep_mask
from drivesplit.registry import register_vision_module
from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision

PRIOR_MODES = ("command", "route", "none")


def split_navigation(nav: Any) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Third positional argument -> ``(command [B] long or None, target_points [B, K, 2] or None)``."""
    if nav is None:
        return None, None
    t = torch.as_tensor(nav)
    if t.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8) and t.ndim <= 2:
        return t.reshape(t.shape[0] if t.ndim else 1, -1)[:, 0].long(), None
    if t.ndim == 3 and t.shape[-1] == 2:
        return None, t.float()
    if t.ndim == 2 and t.shape[-1] == 2:
        return None, t.float()[:, None, :]
    raise ValueError(f"navigation input must be a command [B] (int) or target points [B, K, 2], got {tuple(t.shape)} {t.dtype}")


@register_vision_module("drivesplit")
class DriveSPLITVision(MultiScaleSplitVision):
    """Full DriveSPLIT vision module combining M2 + M3 (+ M4's Log-Bias flag)."""

    method_name = "drivesplit"

    def __init__(self, cfg: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        super().__init__(cfg, **kwargs)
        pol = self.cfg.get("policy", {})
        self.decision_mode = str(pol.get("decision_mode", "expected"))
        self.prior_mode = str(pol.get("prior_mode", "command"))
        if self.prior_mode not in PRIOR_MODES:
            raise ValueError(f"policy.prior_mode must be one of {PRIOR_MODES}, got {self.prior_mode!r}")
        self.prior_cfg = CommandPriorConfig.from_cfg(pol.get("prior"))
        c_cfg = pol.get("corridor", {})
        self.corridor_cfg = CorridorConfig(
            camera_width=int(c_cfg.get("camera_width", 1024)), camera_height=int(c_cfg.get("camera_height", 512)),
            fov_deg=float(c_cfg.get("fov_deg", 110.0)), cam_pos_xyz=tuple(c_cfg.get("cam_pos_xyz", (-1.5, 0.0, 2.0))),
            lane_half_width_m=float(c_cfg.get("lane_half_width_m", 1.75)),
            reaction_time_s=float(c_cfg.get("reaction_time_s", 1.5)), max_decel_mps2=float(c_cfg.get("max_decel_mps2", 6.0)),
        )
        self.camera = self.corridor_cfg.camera()
        self.policy = BudgetPolicy(in_dim=self.embed_dim, base_num_tokens=self.base_num_tokens,
                                   base_head=self.decision_head, encoder=None,
                                   budget_offset=bool(pol.get("budget_offset", True)), n_freq=int(pol.get("n_freq", 4)))
        self.use_area_log_bias = bool(self.cfg.get("vision", {}).get("use_area_log_bias", True))

    # ------------------------------------------------------------------ embeddings (M2)
    def _canvas(self, images: Any) -> torch.Tensor:
        x = tiles_to_canvas(images)
        h_pad, w_pad = (-x.shape[-2]) % 56, (-x.shape[-1]) % 56
        return torch.nn.functional.pad(x, (0, w_pad, 0, h_pad)) if (h_pad or w_pad) else x

    def _coarse_super(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        if hasattr(self, "_embed_multiscale_tokens"):  # M2 branch: pretrained or fallback embeddings
            _, coarse, sup, _, coarse_hw, super_hw = self._embed_multiscale_tokens(x)
        else:  # Phase-0 stub on main: lightweight conv projections
            cg, sg = self.coarse_proj(x), self.super_coarse_proj(x)
            coarse, sup = cg.flatten(2).transpose(1, 2), sg.flatten(2).transpose(1, 2)
            coarse_hw, super_hw = (int(cg.shape[-2]), int(cg.shape[-1])), (int(sg.shape[-2]), int(sg.shape[-1]))
        if coarse_hw != (2 * super_hw[0], 2 * super_hw[1]):
            raise ValueError(f"coarse grid {coarse_hw} is not twice the super grid {super_hw}")
        return coarse, sup, super_hw

    # ------------------------------------------------------------------ prior (M3)
    def _prior(self, bsz: int, speed: torch.Tensor, command: Optional[torch.Tensor], target_points: Optional[torch.Tensor],
               dist: Optional[Any], grid: RegionGrid) -> torch.Tensor:
        if self.prior_mode == "none":
            return torch.zeros(bsz, grid.n_regions)
        if self.prior_mode == "route":
            return route_prior_tensor(speed, target_points, grid=grid, camera=self.camera, cfg=self.prior_cfg)
        if dist is None and target_points is not None:
            dist = torch.floor(torch.linalg.norm(target_points[:, 0, :2].double(), dim=-1))
        cmd = command if command is not None else torch.zeros(bsz, dtype=torch.long)
        return command_prior_tensor(speed, cmd, dist, grid=grid, camera=self.camera, cfg=self.prior_cfg)

    def forward(  # type: ignore[override]
        self,
        images: Any,
        ego_state: Optional[Any],
        target_points: Optional[Any] = None,
        rho: Any = 0.50,
        *,
        command: Optional[Any] = None,
        dist_to_command: Optional[Any] = None,
        decision_mode: Optional[str] = None,
        corridor_mask: Optional[Any] = None,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        t0 = time.perf_counter()
        x = self._canvas(images)
        bsz = int(x.shape[0])
        device = x.device
        cmd_in, tps = split_navigation(target_points)
        if command is not None:
            cmd_in = torch.as_tensor(command).reshape(-1).long()
        speed = (ego_state[:, 0].detach().float().cpu() if ego_state is not None and getattr(ego_state, "ndim", 0) >= 2
                 else torch.zeros(bsz))

        t_patch = time.perf_counter()
        coarse, sup, super_hw = self._coarse_super(x)
        n_tiles = int(images.shape[1]) if getattr(images, "ndim", 0) == 5 else 1
        grid = RegionGrid(rows=super_hw[0], cols=super_hw[1], n_tiles=n_tiles if super_hw[1] % n_tiles == 0 else 1)
        if corridor_mask is not None:
            prior = torch.as_tensor(corridor_mask, dtype=torch.float32).reshape(bsz, grid.n_regions)
        else:
            prior = self._prior(bsz, speed, cmd_in, tps, dist_to_command, grid)
        out = self.policy(sup, rho=rho, v_ego_mps=speed.to(device), command=None if cmd_in is None else cmd_in.to(device),
                          prior=prior.to(device), grid_hw=super_hw)
        mode = decision_mode or self.decision_mode
        keep = self.policy.decide(out, rho, mode=mode)
        asm = assemble_from_keep_mask(coarse, sup, keep, super_hw)
        t_patch_ms = (time.perf_counter() - t_patch) * 1000.0

        t_vit = time.perf_counter()
        tokens, area_k = asm.tokens, asm.area_k
        if getattr(self, "use_pretrained_sparse_encoder", False):
            if asm.packed:
                raise ValueError("the pretrained sparse encoder needs equal lengths; use policy.decision_mode=exact")
            enc = self._run_pretrained_sparse_encoder(
                x=x, tokens=tokens, area_k=area_k, token_patch_size=asm.token_patch_size, token_row=asm.token_row,
                token_col=asm.token_col, token_height=asm.token_height, token_width=asm.token_width,
                fine_hw=(4 * super_hw[0], 4 * super_hw[1]), coarse_hw=(2 * super_hw[0], 2 * super_hw[1]), super_hw=super_hw)
            tokens = enc["hidden_states"]
        t_vit_ms = (time.perf_counter() - t_vit) * 1000.0

        realised = self.policy.realised_rho(keep).detach().cpu()
        aux: Dict[str, Any] = {
            "method": self.method_name,
            "t_patch_ms": t_patch_ms,
            "t_vit_ms": t_vit_ms,
            "t_total_ms": (time.perf_counter() - t0) * 1000.0,
            "num_tokens": int(round(float(np.mean(asm.sample_lengths)))),
            "sample_lengths": list(asm.sample_lengths),
            "target_rho": float(torch.as_tensor(rho, dtype=torch.float32).mean()),
            "effective_rho": float(realised.mean()),
            "realised_rho": realised.tolist(),
            "decision_mode": mode,
            "prior_mode": self.prior_mode,
            "split_probs": out.probs.detach(),
            "keep_mask": keep,
            "corridor_mask": prior.reshape(bsz, super_hw[0], super_hw[1]),
            "token_patch_size": asm.token_patch_size,
            "token_row": asm.token_row,
            "token_col": asm.token_col,
        }
        if grid.cols % grid.n_tiles == 0:
            aux["m5_split_mask"] = canvas_to_tile_major((~keep).cpu().numpy(), grid)
        if asm.packed:
            aux["cu_seqlens"] = asm.cu_seqlens
            aux["max_seqlen"] = max(asm.sample_lengths)
        if self.use_area_log_bias:
            aux["area_log_bias"] = compute_area_log_bias(area_k)
        return VisionOutput(tokens=tokens, area_k=area_k, aux_timing=aux)
