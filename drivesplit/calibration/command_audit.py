"""Member 4: Command Adherence Audit, Setup Checks A-C, and Kinematic Feasibility Oracle.

Covers Member 4's updated plan deliverables:
  1. Setup Checks A-C on the SimLingo fork (`eval_route_as`, `user_flag`, `hist_len=1`).
  2. Offline Command Sensitivity Index (CSI) & Command Influence Share (CIS) on ~500 junction frames.
  3. Kinematic Feasibility Oracle (`D_feas`) and Commitment Gap (`D50 - D_feas`).
  4. Attention-mass summary on command vs. visual tokens.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Sequence, Tuple


@dataclass
class SimLingoChecksACResult:
    check_a_eval_route_as: bool
    check_b_user_flag: bool
    check_c_hist_len_1: bool
    observed_eval_route_as: Any
    observed_user_flag: Any
    observed_hist_len: Any

    @property
    def all_passed(self) -> bool:
        return self.check_a_eval_route_as and self.check_b_user_flag and self.check_c_hist_len_1

    def to_dict(self) -> Dict[str, Any]:
        return {**asdict(self), "all_passed": self.all_passed}


def run_simlingo_checks_ac(
    simlingo_cfg: Dict[str, Any],
    *,
    expected_eval_route_as: str = "command",
    expected_user_flag: bool = True,
    expected_hist_len: int = 1,
) -> SimLingoChecksACResult:
    """Verify Phase 0 Setup Checks A-C on the SimLingo evaluation config/fork."""
    obs_route_as = simlingo_cfg.get("eval_route_as")
    obs_user_flag = simlingo_cfg.get("user_flag")
    obs_hist_len = simlingo_cfg.get("hist_len")

    return SimLingoChecksACResult(
        check_a_eval_route_as=(str(obs_route_as).lower() == str(expected_eval_route_as).lower()),
        check_b_user_flag=(bool(obs_user_flag) is bool(expected_user_flag)),
        check_c_hist_len_1=(obs_hist_len is not None and int(obs_hist_len) == int(expected_hist_len)),
        observed_eval_route_as=obs_route_as,
        observed_user_flag=obs_user_flag,
        observed_hist_len=obs_hist_len,
    )


def _mean_path_l2(
    path_a: Sequence[Tuple[float, float]],
    path_b: Sequence[Tuple[float, float]],
) -> float:
    if len(path_a) != len(path_b) or len(path_a) == 0:
        raise ValueError("Paths must have equal, non-zero length.")
    return sum(
        math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))
        for a, b in zip(path_a, path_b)
    ) / len(path_a)


def compute_csi(
    pred_path_cmd1: Sequence[Tuple[float, float]],
    pred_path_cmd2: Sequence[Tuple[float, float]],
    oracle_path_cmd1: Sequence[Tuple[float, float]],
    oracle_path_cmd2: Sequence[Tuple[float, float]],
    eps: float = 1e-6,
) -> float:
    """Offline Command Sensitivity Index (CSI).

    Measures how much predicted paths separate under swapped commands relative
    to the oracle exit separation:
        CSI = mean_L2(pred(c1), pred(c2)) / max(mean_L2(oracle(c1), oracle(c2)), eps)
    """
    pred_sep = _mean_path_l2(pred_path_cmd1, pred_path_cmd2)
    oracle_sep = _mean_path_l2(oracle_path_cmd1, oracle_path_cmd2)
    return pred_sep / max(oracle_sep, eps)


def compute_d_feas(
    v_ego_mps: float,
    *,
    reaction_time_s: float = 0.5,
    lane_switch_offset_m: float = 3.5,
    max_lat_accel_mps2: float = 3.5,
    target_turn_speed_mps: float = 5.0,
    max_decel_mps2: float = 6.0,
) -> float:
    """Kinematic Feasibility Oracle `D_feas` (shortest physically feasible switching distance, m).

    Combines reaction distance plus the larger of:
      - longitudinal distance needed to execute a smooth lateral switch of `lane_switch_offset_m`
        under lateral acceleration cap `max_lat_accel_mps2`, and
      - longitudinal braking distance needed to decelerate from `v_ego_mps` to `target_turn_speed_mps`.
    """
    v = max(0.0, float(v_ego_mps))
    d_react = v * max(0.0, float(reaction_time_s))

    # Minimum lateral maneuver time (bang-bang / smooth cosine profile: T = sqrt(2 * pi * dy / a_lat))
    t_lat = math.sqrt((2.0 * math.pi * max(0.0, lane_switch_offset_m)) / max(max_lat_accel_mps2, 1e-3))
    d_lat = v * t_lat

    if v > target_turn_speed_mps:
        d_brake = (v * v - target_turn_speed_mps * target_turn_speed_mps) / (
            2.0 * max(max_decel_mps2, 1e-3)
        )
    else:
        d_brake = 0.0

    return d_react + max(d_lat, d_brake)


def compute_commitment_gap(d50_m: float, d_feas_m: float) -> float:
    """Commitment Gap = D50 - D_feas (meters)."""
    return float(d50_m) - float(d_feas_m)


def compute_command_attention_mass(
    attn_probs: Sequence[float],
    visual_indices: Sequence[int],
    command_indices: Sequence[int],
) -> Dict[str, float]:
    """Summarize attention mass allocated to navigation command tokens vs. visual tokens."""
    vis_mass = sum(float(attn_probs[i]) for i in visual_indices)
    cmd_mass = sum(float(attn_probs[i]) for i in command_indices)
    return {
        "visual_attn_mass": vis_mass,
        "command_attn_mass": cmd_mass,
        "command_to_visual_ratio": cmd_mass / max(vis_mass, 1e-12),
    }
