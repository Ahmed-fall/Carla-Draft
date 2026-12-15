"""Member 5: Causal Intervention Harness & Shortcut Audit (Updated Plan).

Implements core counterfactual tests and gating checks:
  - Injection Check: re-feeding model's own generated reasoning text must reproduce
    its original trajectory within ADE < 1e-3 m (deterministic decoding).
  - CAM-blank: camera blanking shift d_CAMBLANK.
  - E-swap: ego-history swap shift d_ESWAP.
  - CMD-swap: navigation command swap shift d_CMD.
  - Shortcut Ratio: d_ESWAP / d_CAMBLANK (rising ratio signals visual collapse).
  - Command Influence Share (CIS): d_CMD / (d_CMD + d_CAMBLANK + d_ESWAP).
  - Normalized content effects (rho_op) for PARAPHRASE, SWAP, NEGATE.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Sequence, Tuple


@dataclass
class InjectionCheckResult:
    ade_m: float
    fde_m: float
    passed: bool
    threshold_m: float = 1e-3


@dataclass
class CausalAuditMetrics:
    d_camblank: float
    d_eswap: float
    d_cmd: float
    shortcut_ratio: float
    cis: float
    injection_pass_rate: float
    rho_paraphrase: float = 0.0
    rho_swap: float = 0.0
    rho_negate: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def compute_waypoint_ade_fde(
    pred_xy: Sequence[Tuple[float, float]],
    ref_xy: Sequence[Tuple[float, float]],
) -> Tuple[float, float]:
    """Compute Average & Final Displacement Error (meters) between 2D waypoint sequences."""
    if len(pred_xy) != len(ref_xy) or len(pred_xy) == 0:
        raise ValueError("pred_xy and ref_xy must have equal, non-zero length.")
    dists = [
        math.hypot(float(p[0]) - float(r[0]), float(p[1]) - float(r[1]))
        for p, r in zip(pred_xy, ref_xy)
    ]
    return sum(dists) / len(dists), dists[-1]


def check_injection_fidelity(
    orig_waypoints: Sequence[Tuple[float, float]],
    reinjected_waypoints: Sequence[Tuple[float, float]],
    threshold_m: float = 1e-3,
) -> InjectionCheckResult:
    """Verify deterministic CoT re-injection reproduces trajectory within ADE < 1e-3 m."""
    ade, fde = compute_waypoint_ade_fde(orig_waypoints, reinjected_waypoints)
    return InjectionCheckResult(
        ade_m=ade,
        fde_m=fde,
        passed=(ade < threshold_m),
        threshold_m=threshold_m,
    )


def compute_shortcut_ratio(d_eswap: float, d_camblank: float, eps: float = 1e-8) -> float:
    """Compute ego-history shortcut ratio = d_ESWAP / d_CAMBLANK."""
    if d_eswap < 0 or d_camblank < 0:
        raise ValueError("Displacement shifts must be non-negative.")
    return float(d_eswap) / max(float(d_camblank), eps)


def compute_command_influence_share(
    d_cmd: float,
    d_camblank: float,
    d_eswap: float,
    eps: float = 1e-8,
) -> float:
    """Compute Command Influence Share CIS = d_CMD / (d_CMD + d_CAMBLANK + d_ESWAP)."""
    if d_cmd < 0 or d_camblank < 0 or d_eswap < 0:
        raise ValueError("Displacement shifts must be non-negative.")
    denom = float(d_cmd) + float(d_camblank) + float(d_eswap)
    return float(d_cmd) / max(denom, eps)


def compute_normalized_content_effect(
    d_op: float,
    d_paraphrase: float,
    d_camblank: float,
    eps: float = 1e-8,
) -> float:
    """Compute normalized reasoning content effect rho_op = max(0, d_op - d_paraphrase) / d_camblank."""
    return max(0.0, float(d_op) - float(d_paraphrase)) / max(float(d_camblank), eps)


def apply_cam_blank(images: Any, fill_value: float = 0.0) -> Any:
    """Zero/constant camera blanking intervention (`CAM-blank`)."""
    try:
        import torch  # type: ignore

        if isinstance(images, torch.Tensor):
            return torch.full_like(images, fill_value)
    except ImportError:
        pass
    raise TypeError("apply_cam_blank expects a PyTorch Tensor.")


def apply_e_swap(ego_state: Any, donor_ego_state: Any) -> Any:
    """Swap ego-history state with donor frame's ego state (`E-swap`)."""
    try:
        import torch  # type: ignore

        if isinstance(ego_state, torch.Tensor) and isinstance(donor_ego_state, torch.Tensor):
            if ego_state.shape != donor_ego_state.shape:
                raise ValueError(
                    f"Shape mismatch in E-swap: {tuple(ego_state.shape)} vs {tuple(donor_ego_state.shape)}"
                )
            return donor_ego_state.clone().to(device=ego_state.device, dtype=ego_state.dtype)
    except ImportError:
        pass
    raise TypeError("apply_e_swap expects PyTorch Tensors.")


def apply_cmd_swap(command: Any, swapped_command: Any) -> Any:
    """Swap navigation command (`CMD-swap`) with a counterfactual feasible command."""
    try:
        import torch  # type: ignore

        if isinstance(command, torch.Tensor):
            swapped = torch.as_tensor(swapped_command, dtype=command.dtype, device=command.device)
            if swapped.shape != command.shape:
                raise ValueError(
                    f"Shape mismatch in CMD-swap: {tuple(command.shape)} vs {tuple(swapped.shape)}"
                )
            return swapped.clone()
    except ImportError:
        pass
    if isinstance(command, int):
        return int(swapped_command)
    raise TypeError("apply_cmd_swap expects a PyTorch Tensor or int command ID.")
