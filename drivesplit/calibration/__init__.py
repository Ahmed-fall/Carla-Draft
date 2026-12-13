"""Member 4: Patch-Area Log-Bias Attention Calibration & Matched-Budget Baselines."""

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

__all__ = [
    "APTVisionBaseline",
    "LoFiVisionBaseline",
    "ToMeVisionBaseline",
    "apply_area_log_bias_to_logits",
    "compute_area_log_bias",
    "compute_visual_to_text_attention_ratio",
]
