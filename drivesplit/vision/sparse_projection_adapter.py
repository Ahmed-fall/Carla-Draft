"""Experimental sparse projection adapter for DriveSPLIT M2.

Maps selected InternViT spatial token features (1024-d) to SimLingo/InternVL
LLM boundary dimension (896-d) as an isolated, learned baseline.

IMPORTANT:
- This is NOT a reproduction of InternVL's original `mlp1`.
- Original `mlp1` expects dense pixel-shuffled features [B,256,4096] and
  applies the original dense projection contract.
- This adapter is a token-wise experimental projection for sparse M2 outputs.
- No teacher-alignment training, no SimLingo integration, and no latency claim.
"""
from __future__ import annotations

from typing import Any

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore


def _require_torch() -> None:
    if torch is None or nn is None:
        raise RuntimeError(
            "PyTorch is required for drivesplit.vision.sparse_projection_adapter"
        )


class SparseProjectionAdapter(nn.Module if nn is not None else object):  # type: ignore[misc]
    """Token-wise learned projection baseline: [B,N,1024] -> [B,N,896].

    The adapter operates only on spatial token features. It does not consume or
    modify CLS tokens and does not touch token metadata/ordering.
    """

    def __init__(self, in_dim: int = 1024, out_dim: int = 896, bias: bool = True) -> None:
        _require_torch()
        super().__init__()  # type: ignore[misc]
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.proj = nn.Linear(self.in_dim, self.out_dim, bias=bias)

    def forward(self, x: Any) -> Any:
        _require_torch()
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
        if x.ndim != 3:
            raise ValueError(
                f"x must have rank 3 [B,N,D], got shape {tuple(x.shape)} (ndim={x.ndim})"
            )
        if int(x.shape[-1]) != self.in_dim:
            raise ValueError(
                f"x last dimension must be {self.in_dim}, got {int(x.shape[-1])} for shape {tuple(x.shape)}"
            )
        # Empty-token case: preserve batch and token dimensions.
        if x.shape[1] == 0:
            return x.new_empty((x.shape[0], 0, self.out_dim))
        return self.proj(x)

    def extra_repr(self) -> str:
        return f"in_dim={self.in_dim}, out_dim={self.out_dim}"
