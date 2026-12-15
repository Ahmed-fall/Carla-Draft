"""Member 4: Command Adherence Audit, Checks A-C, Log-Bias Ablation & Compression Baselines."""

from drivesplit.calibration.area_log_bias import (
    apply_area_log_bias_to_logits,
    compute_area_log_bias,
    compute_visual_to_text_attention_ratio,
)
from drivesplit.calibration.baselines import (
    APTVisionBaseline,
    LoFiVisionBaseline,
    ToMeVisionBaseline,
)
from drivesplit.calibration.command_audit import (
    SimLingoChecksACResult,
    compute_command_attention_mass,
    compute_commitment_gap,
    compute_csi,
    compute_d_feas,
    run_simlingo_checks_ac,
)

__all__ = [
    "APTVisionBaseline",
    "LoFiVisionBaseline",
    "SimLingoChecksACResult",
    "ToMeVisionBaseline",
    "apply_area_log_bias_to_logits",
    "compute_area_log_bias",
    "compute_command_attention_mass",
    "compute_commitment_gap",
    "compute_csi",
    "compute_d_feas",
    "compute_visual_to_text_attention_ratio",
    "run_simlingo_checks_ac",
]
