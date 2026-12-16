"""Shared Vision Module Contract (Integration Rule 1).

Every vision module owned by Member 2 (SPLIT), Member 3 (Dynamic PPO Policy),
and Member 4 (APT / LoFi / ToMe / Log-Bias) MUST implement:

    forward(images, ego_state, target_points, rho) -> (tokens, area_k, aux_timing)

This allows Member 1 (CARLA closed-loop evaluator) and Member 5 (Causal Harness)
to swap any model through a single `vision.method` flag in `config.yaml` without
modifying evaluation code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import IntEnum
from typing import Any, Dict, NamedTuple, Optional, Tuple

try:
    import torch
    import torch.nn as nn

    _BASE_MODULE = nn.Module
except ImportError:  # pragma: no cover - pure-Python fallback for non-GPU tools
    torch = None  # type: ignore
    nn = None  # type: ignore

    class _FallbackModule:
        pass

    _BASE_MODULE = _FallbackModule


class NavigationCommand(IntEnum):
    """CARLA / Bench2Drive high-level navigation commands (RoadOption).

    Values 1..6 match SimLingo's command prompt map (third_party/simlingo team_code/agent_simlingo.py
    L492-499). The full NavInput contract replaces the third forward() argument in contract v2
    (docs/DECISIONS.md, D3).
    """

    VOID = 0
    LEFT = 1
    RIGHT = 2
    STRAIGHT = 3
    LANE_FOLLOW = 4
    CHANGE_LANE_LEFT = 5
    CHANGE_LANE_RIGHT = 6


NUM_NAV_COMMANDS = 7
VALID_PATCH_AREAS = (1, 4, 16)
REQUIRED_AUX_TIMING_KEYS = ("t_patch_ms", "t_vit_ms", "effective_rho", "num_tokens")


class VisionOutput(NamedTuple):
    """Structured tuple returned by every DriveSPLIT vision module.

    Because `VisionOutput` subclasses `tuple`, callers can unpack directly:
        tokens, area_k, aux_timing = vision_module(images, ego_state, target_points, rho)
    """

    tokens: Any  # Tensor[B, N, D] or packed Tensor[total_N, D] (with cu_seqlens in aux_timing)
    area_k: Any  # Tensor[B, N] or Tensor[total_N], integer patch area k in {1, 4, 16}
    aux_timing: Dict[str, Any]  # Timing & diagnostics dict (ms, effective_rho, cu_seqlens, ...)


class BaseVisionModule(_BASE_MODULE, ABC):  # type: ignore[misc]
    """Abstract base class for all DriveSPLIT vision encoders/compressors."""

    method_name: str = "base"

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        if nn is not None:
            super().__init__()
        self.cfg = cfg or {}
        vision_cfg = self.cfg.get("vision", {})
        self.base_num_tokens: int = int(vision_cfg.get("base_num_tokens", 512))
        self.embed_dim: int = int(vision_cfg.get("embed_dim", 1024))

    @abstractmethod
    def forward(
        self,
        images: Any,
        ego_state: Optional[Any],
        target_points: Optional[Any],
        rho: float = 1.0,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        """Encode camera frames into visual tokens under target token budget `rho`.

        Args:
            images: Front camera tensor `[B, C, H, W]` or tiled `[B, T, C, H, W]`.
            ego_state: Ego telemetry tensor `[B, E]` (index 0 = ego speed `v_ego` m/s).
            target_points: Navigation target points `[B, K, 2]` in ego frame (x, y meters).
            rho: Target active visual token fraction in `(0, 1]` relative to 512 tokens.

        Returns:
            Tuple `(tokens, area_k, aux_timing)`:
              - `tokens`: Visual feature tensor `[B, N, D]` (or packed `[sum_N, D]`).
              - `area_k`: Patch area factor per visual token (`1`, `4`, or `16`) matching `tokens`
                leading dimensions, used by Member 4's `+log(k)` Patch-Area Log-Bias.
              - `aux_timing`: Dict containing at least `t_patch_ms`, `t_vit_ms`, `effective_rho`,
                `num_tokens`, plus optional `cu_seqlens`, `max_seqlen`, `split_probs`, `corridor_mask`.
        """
        raise NotImplementedError

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if nn is not None:
            return super().__call__(*args, **kwargs)
        return self.forward(*args, **kwargs)


def validate_vision_output(
    output: Tuple[Any, Any, Dict[str, Any]],
    *,
    expected_embed_dim: Optional[int] = None,
    base_num_tokens: int = 512,
    check_finite: bool = True,
) -> None:
    """Validate that a vision module's output strictly complies with Integration Rule 1."""
    if not isinstance(output, tuple) or len(output) != 3:
        raise TypeError(
            "Vision module must return a 3-tuple (tokens, area_k, aux_timing), "
            f"got {type(output).__name__}."
        )

    tokens, area_k, aux_timing = output

    if not isinstance(aux_timing, dict):
        raise TypeError(f"aux_timing must be a dict, got {type(aux_timing).__name__}.")

    missing = [k for k in REQUIRED_AUX_TIMING_KEYS if k not in aux_timing]
    if missing:
        raise KeyError(f"aux_timing missing required keys: {missing}")

    if torch is not None and isinstance(tokens, torch.Tensor):
        if tokens.ndim not in (2, 3):
            raise ValueError(f"tokens must be 2D [sum_N, D] or 3D [B, N, D], got shape {tuple(tokens.shape)}")
        if expected_embed_dim is not None and tokens.shape[-1] != expected_embed_dim:
            raise ValueError(
                f"tokens embed_dim mismatch: expected {expected_embed_dim}, got {tokens.shape[-1]}"
            )
        if check_finite and not torch.isfinite(tokens).all():
            raise ValueError("tokens contains NaN or Inf values.")

        if not isinstance(area_k, torch.Tensor):
            raise TypeError(f"area_k must be a torch.Tensor when tokens is a Tensor, got {type(area_k).__name__}")
        if tuple(area_k.shape) != tuple(tokens.shape[:-1]):
            raise ValueError(
                f"area_k shape {tuple(area_k.shape)} must match tokens leading shape {tuple(tokens.shape[:-1])}"
            )
        if (area_k < 1).any():
            raise ValueError("area_k entries must all be >= 1.")

    eff_rho = float(aux_timing["effective_rho"])
    if not (0.0 < eff_rho <= 1.05):
        raise ValueError(f"aux_timing['effective_rho'] out of expected bounds (0, 1.05]: {eff_rho}")

    if base_num_tokens <= 0:
        raise ValueError("base_num_tokens must be positive.")
