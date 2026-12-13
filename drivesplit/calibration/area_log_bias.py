"""Member 4: Zero-Parameter Patch-Area Log-Bias (+log k).

When a coarse visual token covers k in {4, 16} fine sub-patches, it receives
only one attention key in Qwen2-0.5B. Adding +log(k) to its visual attention
logits restores expected visual attention mass with zero extra parameters:

    softmax(q^T k_j / sqrt(d) + log(area_j))
"""

from __future__ import annotations

import math
from typing import Any, List, Sequence, Union


def compute_area_log_bias(area_k: Any) -> Any:
    """Compute `+log(k)` elementwise for patch area `k >= 1`.

    Works on PyTorch tensors as well as pure-Python sequences (for unit tests).
    """
    try:
        import torch  # type: ignore

        if isinstance(area_k, torch.Tensor):
            return torch.log(area_k.to(dtype=torch.float32).clamp(min=1.0))
    except ImportError:
        pass

    if isinstance(area_k, (int, float)):
        return math.log(max(1.0, float(area_k)))
    return [compute_area_log_bias(x) for x in area_k]


def apply_area_log_bias_to_logits(
    attn_logits: Any,
    area_k: Any,
    visual_token_slice: slice,
) -> Any:
    """Add `+log(k)` onto the key dimension of visual attention logits `[B, H, Q, K]`.

    Member 4 hooks this into Qwen2-0.5B's `Qwen2Attention` forward pass.
    """
    import torch  # type: ignore

    log_bias = compute_area_log_bias(area_k).to(dtype=attn_logits.dtype, device=attn_logits.device)
    # Broadcast [B, N_vis] -> [B, 1, 1, N_vis]
    if log_bias.ndim == 2:
        log_bias = log_bias[:, None, None, :]
    elif log_bias.ndim == 1:
        log_bias = log_bias[None, None, None, :]

    calibrated = attn_logits.clone()
    calibrated[..., visual_token_slice] = calibrated[..., visual_token_slice] + log_bias
    return calibrated


def compute_visual_to_text_attention_ratio(
    attn_probs: Sequence[float],
    num_visual_tokens: int,
) -> float:
    """Compute ratio of total attention mass on visual keys vs. non-visual (ego/text) keys."""
    if num_visual_tokens <= 0 or num_visual_tokens >= len(attn_probs):
        raise ValueError("num_visual_tokens must split attn_probs into non-empty visual & text parts.")
    vis_mass = sum(float(p) for p in attn_probs[:num_visual_tokens])
    txt_mass = sum(float(p) for p in attn_probs[num_visual_tokens:])
    return vis_mass / max(txt_mass, 1e-12)
