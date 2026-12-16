"""Shared Vision Module Contract v2 (Integration Rule 1, docs/DECISIONS.md D3).

Every vision module owned by Member 2 (SPLIT), Member 3 (Dynamic PPO Policy),
and Member 4 (APT / LoFi / ToMe / Log-Bias) MUST implement:

    forward(images, ego_state, nav: NavInput, rho) -> (tokens, area_k, aux_timing)

``NavInput`` always carries the command, the next command, the two route target points, the
distance SimLingo writes in its prompt and ``route_as`` (what the LLM prompt contains). Splitter
inputs are map-free: camera, ego speed and the Leaderboard global plan (target points, RoadOption),
the inputs every Bench2Drive agent receives.

Migration (staged): an integer tensor (command or target points?) or ``None`` raises ``TypeError``.
A float target-point tensor ``[B, K, 2]`` is still converted to a ``NavInput`` with a
``FutureWarning`` until follow-up FU-3, where M2's remaining call sites move to ``NavInput``; after
that it raises too.

This lets Member 1 (CARLA closed-loop evaluator) and Member 5 (Causal Harness) swap any model through
a single `vision.method` flag in `config.yaml` without modifying evaluation code.
"""

from __future__ import annotations

import warnings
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
    L492-499). VOID (0) means "no command known".
    """

    VOID = 0
    LEFT = 1
    RIGHT = 2
    STRAIGHT = 3
    LANE_FOLLOW = 4
    CHANGE_LANE_LEFT = 5
    CHANGE_LANE_RIGHT = 6


NUM_NAV_COMMANDS = 7
ROUTE_AS = ("target_point", "command")


def _int_dtype(t: Any) -> bool:
    return t.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


class NavInput(NamedTuple):
    """Navigation input of every vision module (contract v2, docs/DECISIONS.md D3).

    Build it with ``NavInput.build(...)``, which computes the distance exactly as SimLingo writes it in
    its command prompt (``int(|target point|)``, third_party/simlingo team_code/agent_simlingo.py
    L490-491) and validates every field.
    """

    command: Any  # LongTensor [B], RoadOption 0..6 (agent far_command; 0 = VOID / unknown)
    next_command: Any  # LongTensor [B]
    target_points: Any  # FloatTensor [B, 2, 2] ego frame (x forward, y right): [tp, next_tp]
    dist_to_command_m: Any  # LongTensor [B] = int(|tp0|), the distance in SimLingo's prompt
    route_as: str = "target_point"  # what the LLM prompt contains: "target_point" | "command"

    @classmethod
    def build(cls, target_points: Any, command: Any = None, *, next_command: Any = None,
              route_as: str = "target_point") -> "NavInput":
        """Target points ``[B, 2, 2]`` (or ``[B, 1, 2]`` / ``[B, 2]`` for one point, reused as the next
        one); command / next_command ``[B]`` (default VOID / the command)."""
        if torch is None:  # pragma: no cover
            raise RuntimeError("PyTorch is required to build a NavInput")
        tp = torch.as_tensor(target_points, dtype=torch.float32)
        if tp.ndim == 2 and tp.shape[-1] == 2:
            tp = tp[:, None, :]
        if tp.ndim != 3 or tp.shape[-1] != 2 or tp.shape[1] not in (1, 2):
            raise ValueError(f"target_points must be [B, 2, 2] (or [B, 1, 2] / [B, 2]), got {tuple(tp.shape)}")
        if tp.shape[1] == 1:
            tp = tp.repeat(1, 2, 1)
        bsz = int(tp.shape[0])
        cmd = (torch.zeros(bsz, dtype=torch.long) if command is None
               else torch.as_tensor(command).reshape(-1).long())
        nxt = cmd.clone() if next_command is None else torch.as_tensor(next_command).reshape(-1).long()
        dist = torch.linalg.norm(tp[:, 0].double(), dim=-1).floor().long()
        return cls(cmd, nxt, tp, dist, route_as).validated(bsz)

    def validated(self, batch_size: Optional[int] = None) -> "NavInput":
        """Check every field; returns ``self`` so calls can be chained."""
        if self.route_as not in ROUTE_AS:
            raise ValueError(f"NavInput.route_as must be one of {ROUTE_AS}, got {self.route_as!r}")
        tp = self.target_points
        if not (isinstance(tp, torch.Tensor) and tp.ndim == 3 and tuple(tp.shape[1:]) == (2, 2)
                and tp.is_floating_point()):
            raise ValueError(f"NavInput.target_points must be a float tensor [B, 2, 2], got {getattr(tp, 'shape', tp)}")
        bsz = int(tp.shape[0]) if batch_size is None else int(batch_size)
        if int(tp.shape[0]) != bsz:
            raise ValueError(f"NavInput batch {int(tp.shape[0])} does not match the images batch {bsz}")
        for name in ("command", "next_command", "dist_to_command_m"):
            t = getattr(self, name)
            if not (isinstance(t, torch.Tensor) and t.ndim == 1 and int(t.shape[0]) == bsz and _int_dtype(t)):
                raise ValueError(f"NavInput.{name} must be an integer tensor [{bsz}], got {getattr(t, 'shape', t)}")
        for name in ("command", "next_command"):
            t = getattr(self, name)
            if bool(((t < 0) | (t >= NUM_NAV_COMMANDS)).any()):
                raise ValueError(f"NavInput.{name} values must be RoadOption ids 0..{NUM_NAV_COMMANDS - 1}")
        if bool((self.dist_to_command_m < 0).any()):
            raise ValueError("NavInput.dist_to_command_m must be >= 0")
        return self

    def to(self, device: Any) -> "NavInput":
        return NavInput(self.command.to(device), self.next_command.to(device), self.target_points.to(device),
                        self.dist_to_command_m.to(device), self.route_as)


def as_nav_input(nav: Any, batch_size: int, *, _stacklevel: int = 2) -> NavInput:
    """Third forward() argument -> validated ``NavInput`` (staged migration, see the module docstring)."""
    if isinstance(nav, NavInput):
        return nav.validated(batch_size)
    if torch is not None and isinstance(nav, torch.Tensor) and nav.is_floating_point() and nav.shape[-1:] == (2,):
        warnings.warn(
            "Vision modules take a NavInput as third argument (contract v2, docs/DECISIONS.md D3); raw target "
            "points are converted with command VOID until FU-3 and will then be rejected. Use NavInput.build().",
            FutureWarning, stacklevel=_stacklevel,
        )
        return NavInput.build(nav).validated(batch_size)
    raise TypeError(
        "The third vision-module argument must be a drivesplit.interfaces.NavInput (contract v2, "
        f"docs/DECISIONS.md D3), got {type(nav).__name__}"
        + (" with an integer dtype (command or target points is ambiguous)" if torch is not None
           and isinstance(nav, torch.Tensor) else "")
        + ". Build one with NavInput.build(target_points, command, route_as=...)."
    )
VALID_PATCH_AREAS = (1, 4, 16)
REQUIRED_AUX_TIMING_KEYS = ("t_patch_ms", "t_vit_ms", "effective_rho", "num_tokens")


class VisionOutput(NamedTuple):
    """Structured tuple returned by every DriveSPLIT vision module.

    Because `VisionOutput` subclasses `tuple`, callers can unpack directly:
        tokens, area_k, aux_timing = vision_module(images, ego_state, nav, rho)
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
        nav: NavInput,
        rho: float = 1.0,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        """Encode camera frames into visual tokens under target token budget `rho`.

        Args:
            images: Front camera tensor `[B, C, H, W]` or tiled `[B, T, C, H, W]`.
            ego_state: Ego telemetry tensor `[B, E]` (index 0 = ego speed `v_ego` m/s).
            nav: Validated `NavInput` (the base class normalises the argument before `forward`).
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
        if torch is not None:
            args, kwargs = self._normalise_nav(args, kwargs)
        if nn is not None:
            return super().__call__(*args, **kwargs)
        return self.forward(*args, **kwargs)

    @staticmethod
    def _normalise_nav(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        """Turn the third argument (positional, ``nav=`` or legacy ``target_points=``) into a NavInput."""
        images = args[0] if args else kwargs.get("images")
        bsz = int(images.shape[0]) if getattr(images, "ndim", 0) >= 1 else 1
        if len(args) >= 3:
            return (*args[:2], as_nav_input(args[2], bsz, _stacklevel=4), *args[3:]), kwargs
        kwargs = dict(kwargs)
        key = "nav" if "nav" in kwargs else ("target_points" if "target_points" in kwargs else None)
        if key is None:
            raise TypeError("vision modules need a NavInput as third argument (contract v2, docs/DECISIONS.md D3)")
        kwargs["nav"] = as_nav_input(kwargs.pop(key), bsz, _stacklevel=4)
        return args, kwargs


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
