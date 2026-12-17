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


class Patch28ToMLP1Adapter(nn.Module if nn is not None else object):  # type: ignore[misc]
    """Learned Patch-28 adapter: [B,N,1024] -> [B,N,4096] (pre-MLP1 feature space).

    Purpose:
    - Bridge M2 Patch-28 hidden states to the original InternVL/SimLingo MLP1
      input space (pixel-shuffle output width = hidden_dim*4 = 4096 for 1024-d ViT).
    - This is a genuine trainable projection (nn.Linear), NOT repeat/tile/copy.

    Intended fixed first-pass contract (enforced by M2 integration when enabled):
    - Patch-28 only (token_patch_size == 28)
    - full 16x16 grid => N == 256 for 448x448
    - rho == 1.0 (all-28 base selection)

    The adapter outputs pre-MLP1 features; frozen pretrained mlp1 is applied
    separately by the M2 integration when available.
    """

    def __init__(self, in_dim: int = 1024, out_dim: int = 4096, bias: bool = True) -> None:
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
        if x.shape[1] == 0:
            return x.new_empty((x.shape[0], 0, self.out_dim))
        return self.proj(x)

    def extra_repr(self) -> str:
        return f"in_dim={self.in_dim}, out_dim={self.out_dim}"


class Patch56ToMLP1Adapter(nn.Module if nn is not None else object):  # type: ignore[misc]
    """Learned Patch-56 adapter: [B,N,1024] -> [B,N,4,4096] pre-MLP1 group features.

    One 56x56 token covers a 4x4 fine (14px) cell region, which corresponds to
    2x2 output pixel-shuffle groups (4 groups total). Each output group requires
    a 4096-d pre-MLP1 vector (concatenation of 4 fine 1024-d slots) before the
    original frozen MLP1 (4096->896).

    This adapter maps one 56px token to 4 group vectors in deterministic spatial
    order: [(oh_off=0,ow_off=0), (0,1), (1,0), (1,1)] within the 56px region.

    IMPORTANT:
    - This is a learned approximation (NOT dense-equivalent to original 14px
      pixel-shuffle+MLP1 path). It is only a structural/contract adapter.
    - No training/accuracy is claimed by forward-pass correctness alone.
    - Used only when explicitly enabled for mixed-scale projection.
    """

    def __init__(self, in_dim: int = 1024, group_out_dim: int = 4096, bias: bool = True) -> None:
        _require_torch()
        super().__init__()  # type: ignore[misc]
        self.in_dim = int(in_dim)
        self.group_out_dim = int(group_out_dim)
        self.out_dim = int(group_out_dim) * 4
        self.proj = nn.Linear(self.in_dim, self.out_dim, bias=bias)

    def forward(self, x: Any) -> Any:
        """Return [B,N,4,group_out_dim] pre-MLP1 group vectors."""
        _require_torch()
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
        if x.ndim != 3:
            raise ValueError(f"x must have rank 3 [B,N,D], got shape {tuple(x.shape)} (ndim={x.ndim})")
        if int(x.shape[-1]) != self.in_dim:
            raise ValueError(f"x last dimension must be {self.in_dim}, got {int(x.shape[-1])} for shape {tuple(x.shape)}")
        if x.shape[1] == 0:
            return x.new_empty((x.shape[0], 0, 4, self.group_out_dim))
        y = self.proj(x)
        return y.reshape(x.shape[0], x.shape[1], 4, self.group_out_dim)

    def extra_repr(self) -> str:
        return f"in_dim={self.in_dim}, group_out_dim={self.group_out_dim}, out_dim={self.out_dim}"
