"""Member 3: command- and kinematics-conditioned wrapper around M2's split decision head.

Updated plan, M3 work item (2): "condition Member 2's decision head on (rho, v_ego, command_emb)".

M2's ``SplitDecisionHead`` (``drivesplit/vision/multiscale_patchifier.py``) builds conditioning
tokens ``cond_mlp([rho, v_ego / 30, prior_i])`` and lets the region tokens cross-attend to them.
Neither stream carries a position, so the head is permutation-equivariant over regions: a region
cannot tell which conditioning token holds *its own* prior value, and the spatial prior can only act
as a set statistic (design.md D.3). This wrapper keeps M2's modules and weights and adds, all
zero-initialised:

* ``query_cond``: ``Linear([rho, v_norm, prior_i, fourier(row, col)]) -> head_dim`` added to each
  region's own query, so the prior and the region position reach the right token;
* ``cmd_emb``: an embedding of SimLingo's navigation command (ids 0..6, 0 = unknown) added to both
  the query and the conditioning stream.

With the zero initialisation the wrapper's ``sigmoid(logits)`` equals M2's head output exactly, so a
warm-started M2 head is a valid starting point (tested). ``forward`` returns logits and the decoder
features (the critic reads the features).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn

from drivesplit.policy.command_prior import NUM_COMMAND_IDS

V_EGO_NORM_MPS = 30.0  # M2 normalises speed as v / 30 (multiscale_patchifier.forward)


def fourier_positions(rows: int, cols: int, n_freq: int = 4, *, device: Any = None) -> torch.Tensor:
    """``[rows * cols, 4 * n_freq]`` sin/cos features of region centres in ``[0, 1]^2`` (row-major)."""
    r = (torch.arange(rows, device=device, dtype=torch.float32) + 0.5) / rows
    c = (torch.arange(cols, device=device, dtype=torch.float32) + 0.5) / cols
    rr, cc = torch.meshgrid(r, c, indexing="ij")
    coords = torch.stack([rr.reshape(-1), cc.reshape(-1)], dim=-1)  # [N, 2]
    freqs = (2.0 ** torch.arange(n_freq, device=device, dtype=torch.float32)) * math.pi
    ang = coords[:, :, None] * freqs[None, None, :]  # [N, 2, F]
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).reshape(rows * cols, 4 * n_freq)


def _as_batch(x: Any, bsz: int, *, device: Any, dtype: torch.dtype, name: str) -> torch.Tensor:
    t = torch.as_tensor(x, device=device, dtype=dtype)
    if t.ndim == 0:
        return t.expand(bsz)
    t = t.reshape(-1)
    if t.shape[0] == 1 and bsz != 1:
        return t.expand(bsz)
    if t.shape[0] != bsz:
        raise ValueError(f"{name} has {t.shape[0]} entries for a batch of {bsz}")
    return t


def build_m2_head(in_dim: int, head_dim: int = 192, num_heads: int = 4, num_layers: int = 2) -> nn.Module:
    """Instantiate whichever ``SplitDecisionHead`` M2 currently ships (main stub or M2 branch)."""
    from drivesplit.vision.multiscale_patchifier import SplitDecisionHead

    return SplitDecisionHead(in_dim=in_dim, head_dim=head_dim, num_heads=num_heads, num_layers=num_layers)


class CommandConditionedDecisionHead(nn.Module):
    """M2 decision head + per-region query conditioning + command embedding (zero-initialised)."""

    def __init__(self, base_head: nn.Module, *, n_freq: int = 4, num_commands: int = NUM_COMMAND_IDS) -> None:
        super().__init__()
        for attr in ("in_proj", "cond_mlp", "cross_attn", "out_head"):
            if not hasattr(base_head, attr):
                raise TypeError(f"base_head lacks `{attr}`; expected M2's SplitDecisionHead")
        self.base = base_head
        self.head_dim = int(base_head.in_proj.out_features)
        self.in_dim = int(base_head.in_proj.in_features)
        self.n_freq = int(n_freq)
        self.query_cond = nn.Linear(3 + 4 * self.n_freq, self.head_dim)
        self.cmd_emb = nn.Embedding(int(num_commands), self.head_dim)
        nn.init.zeros_(self.query_cond.weight)
        nn.init.zeros_(self.query_cond.bias)
        nn.init.zeros_(self.cmd_emb.weight)
        self._pos_cache: dict = {}

    def _positions(self, grid_hw: Tuple[int, int], device: Any) -> torch.Tensor:
        key = (int(grid_hw[0]), int(grid_hw[1]), str(device))
        if key not in self._pos_cache:
            self._pos_cache[key] = fourier_positions(grid_hw[0], grid_hw[1], self.n_freq, device=device)
        return self._pos_cache[key]

    def forward(
        self,
        region_tokens: torch.Tensor,
        *,
        rho: Any,
        v_ego_mps: Any = None,
        command: Any = None,
        prior: Optional[torch.Tensor] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``region_tokens [B, N, D]`` -> ``(logits [B, N], features [B, N, head_dim])``.

        ``rho``, ``v_ego_mps`` and ``command`` are scalars or ``[B]``; ``prior`` is ``[B, N]``.
        ``grid_hw`` (rows, cols) gives the region layout for the position features; default: one row.
        """
        if region_tokens.ndim != 3:
            raise ValueError(f"region_tokens must be [B, N, D], got {tuple(region_tokens.shape)}")
        bsz, n, _ = region_tokens.shape
        device = region_tokens.device
        dtype = self.base.in_proj.weight.dtype
        rows, cols = grid_hw if grid_hw is not None else (1, n)
        if rows * cols != n:
            raise ValueError(f"grid_hw {grid_hw} does not match {n} regions")

        rho_b = _as_batch(rho, bsz, device=device, dtype=dtype, name="rho")
        v_b = (torch.zeros(bsz, device=device, dtype=dtype) if v_ego_mps is None
               else _as_batch(v_ego_mps, bsz, device=device, dtype=dtype, name="v_ego_mps") / V_EGO_NORM_MPS)
        cmd_b = (torch.zeros(bsz, device=device, dtype=torch.long) if command is None
                 else _as_batch(command, bsz, device=device, dtype=torch.long, name="command"))
        cmd_b = torch.where((cmd_b >= 0) & (cmd_b < self.cmd_emb.num_embeddings), cmd_b, torch.zeros_like(cmd_b))
        if prior is None:
            prior_t = torch.zeros(bsz, n, device=device, dtype=dtype)
        else:
            prior_t = torch.as_tensor(prior, device=device, dtype=dtype).reshape(bsz, n)

        # M2's exact streams (multiscale_patchifier.SplitDecisionHead.forward)
        x = self.base.in_proj(region_tokens.to(dtype=dtype))
        cond_in = torch.stack([rho_b[:, None].expand(bsz, n), v_b[:, None].expand(bsz, n), prior_t], dim=-1)
        memory = self.base.cond_mlp(cond_in)

        # M3 additions (zero at init)
        cmd_vec = self.cmd_emb(cmd_b)[:, None, :]
        pos = self._positions((rows, cols), device).to(dtype=dtype)[None].expand(bsz, n, -1)
        x = x + self.query_cond(torch.cat([cond_in, pos], dim=-1)) + cmd_vec
        memory = memory + cmd_vec

        h = self.base.cross_attn(tgt=x, memory=memory)
        logits = self.base.out_head(h).squeeze(-1)
        return logits, h

    def m3_parameters(self) -> list:
        """Parameters added by M3 (the rest belong to M2's head)."""
        return list(self.query_cond.parameters()) + list(self.cmd_emb.parameters())
