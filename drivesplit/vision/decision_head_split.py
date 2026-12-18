"""SPLIT-faithful Decision Head (Phase A architecture).

Faithful baseline (default):
- Query: parent embedding z_i^parent
- Keys/Values: four child embeddings Z_i^children
- Cross-attention summarizes child information relative to parent
- Concatenate [z_i^parent; c_i]
- 2-layer MLP + sigmoid -> split probability p_i

The baseline is independent of rho, v_ego, and corridor conditioning.
Driving-context conditioning is an optional extension, disabled by default.
"""

from __future__ import annotations

from typing import Any, Optional

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore


def _require_torch() -> None:
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required for drivesplit.vision.decision_head_split")


class SplitDecisionHeadSPLIT(nn.Module if nn is not None else object):  # type: ignore[misc]
    """Faithful SPLIT decision head.

    Inputs are pre-positional embeddings.
    """

    def __init__(
        self,
        embed_dim: int = 1024,
        num_heads: int = 4,
        mlp_hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        use_driving_context: bool = False,
        context_dim: int = 0,
        attn_proj_dim: Optional[int] = None,
        preset: Optional[str] = None,
    ) -> None:
        _require_torch()
        super().__init__()  # type: ignore[misc]
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.preset = None if preset is None else str(preset).lower().strip()
        # Presets (explicit). "plan_1m" targets ~1.05M params for embed_dim=1024,num_heads=4 (plan "~1.1M").
        if self.preset in (None, "", "default", "legacy"):
            resolved_attn = int(embed_dim) if attn_proj_dim is None else int(attn_proj_dim)
            resolved_mlp = int(embed_dim) if mlp_hidden_dim is None else int(mlp_hidden_dim)
        elif self.preset in {"plan_1m", "plan_1_1m", "1m"}:
            # D=1024,H=4: q/k/v=3*(1024*160+160)=492000, attn_out=(160*1024+1024)=164864,
            # mlp= (2048*192+192) + (192*1+1)=393601 => total=1,050,465
            resolved_attn = 160 if attn_proj_dim is None else int(attn_proj_dim)
            resolved_mlp = 192 if mlp_hidden_dim is None else int(mlp_hidden_dim)
        else:
            raise ValueError(f"Unsupported SplitDecisionHeadSPLIT preset={preset!r}")
        self.mlp_hidden_dim = int(resolved_mlp)
        self.attn_proj_dim = int(resolved_attn)
        self.use_driving_context = bool(use_driving_context)
        self.context_dim = int(context_dim)

        if self.embed_dim <= 0:
            raise ValueError(f"embed_dim must be > 0, got {self.embed_dim}")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, got {self.num_heads}")
        if self.attn_proj_dim <= 0:
            raise ValueError(f"attn_proj_dim must be > 0, got {self.attn_proj_dim}")
        if self.attn_proj_dim % self.num_heads != 0:
            raise ValueError(
                f"attn_proj_dim={self.attn_proj_dim} must be divisible by num_heads={self.num_heads}"
            )

        self.q_proj = nn.Linear(self.embed_dim, self.attn_proj_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.attn_proj_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.attn_proj_dim)
        self.attn_out = nn.Linear(self.attn_proj_dim, self.embed_dim)
        self.attn_dropout = nn.Dropout(float(dropout))

        mlp_in = self.embed_dim * 2
        if self.use_driving_context:
            if self.context_dim <= 0:
                raise ValueError("context_dim must be > 0 when use_driving_context=True")
            self.context_proj = nn.Linear(self.context_dim, self.embed_dim)
            mlp_in = self.embed_dim * 3
        else:
            self.context_proj = None

        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, self.mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(self.mlp_hidden_dim, 1),
        )

    def _validate_inputs(self, parent_embeds: Any, child_embeds: Any, child_valid_mask: Optional[Any]) -> None:
        if not isinstance(parent_embeds, torch.Tensor) or not isinstance(child_embeds, torch.Tensor):
            raise TypeError("parent_embeds and child_embeds must be torch.Tensors")
        if parent_embeds.ndim != 3:
            raise ValueError(f"parent_embeds must be [B,P,D], got {tuple(parent_embeds.shape)}")
        if child_embeds.ndim != 4:
            raise ValueError(f"child_embeds must be [B,P,C,D], got {tuple(child_embeds.shape)}")
        b, p, d = parent_embeds.shape
        b2, p2, c, d2 = child_embeds.shape
        if b2 != b or p2 != p or d2 != d:
            raise ValueError(
                f"child_embeds shape {tuple(child_embeds.shape)} incompatible with parent_embeds {tuple(parent_embeds.shape)}"
            )
        if d != self.embed_dim:
            raise ValueError(f"Embedding dim {d} does not match head embed_dim={self.embed_dim}")
        if c != 4:
            raise ValueError(f"SPLIT quadtree expects exactly 4 children per parent, got C={c}")
        if child_valid_mask is not None:
            if not isinstance(child_valid_mask, torch.Tensor):
                raise TypeError("child_valid_mask must be a torch.Tensor when provided")
            if tuple(child_valid_mask.shape) != (b, p, c):
                raise ValueError(
                    f"child_valid_mask shape {tuple(child_valid_mask.shape)} must be {(b, p, c)}"
                )

    def forward(
        self,
        parent_embeds: Any,
        child_embeds: Any,
        child_valid_mask: Optional[Any] = None,
        context: Optional[Any] = None,
    ) -> Any:
        """Return split probabilities [B,P]."""
        _require_torch()
        self._validate_inputs(parent_embeds, child_embeds, child_valid_mask)

        b, p, d = parent_embeds.shape
        c = child_embeds.shape[2]
        attn_dim = self.attn_proj_dim
        head_dim = attn_dim // self.num_heads
        # Flatten parents into batch dimension; each parent attends only to its own 4 children.
        q = self.q_proj(parent_embeds).reshape(b * p, 1, self.num_heads, head_dim).transpose(1, 2)
        k = self.k_proj(child_embeds).reshape(b * p, c, self.num_heads, head_dim).transpose(1, 2)
        v = self.v_proj(child_embeds).reshape(b * p, c, self.num_heads, head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)  # [B*P,H,1,C]
        if child_valid_mask is not None:
            mask = child_valid_mask.reshape(b * p, 1, 1, c)
            if mask.dtype != torch.bool:
                mask = mask > 0
            # Prevent all-masked rows (would produce NaN softmax); reject explicitly.
            if torch.any(~mask.all(dim=-1)):
                # rows where all children invalid
                pass
            all_invalid = (~mask).all(dim=-1)
            if torch.any(all_invalid):
                raise ValueError("child_valid_mask marks all children invalid for at least one parent")
            attn_scores = attn_scores.masked_fill(~mask, torch.finfo(attn_scores.dtype).min)

        attn = torch.softmax(attn_scores, dim=-1)
        attn = self.attn_dropout(attn)
        ctx = torch.matmul(attn, v)  # [B*P,H,1,head_dim]
        ctx = ctx.transpose(1, 2).reshape(b * p, 1, attn_dim).squeeze(1)
        ctx = self.attn_out(ctx)
        parent_flat = parent_embeds.reshape(b * p, d)
        feat = torch.cat([parent_flat, ctx], dim=-1)

        if self.use_driving_context:
            if context is None:
                raise ValueError("context is required when use_driving_context=True")
            if not isinstance(context, torch.Tensor):
                context = torch.as_tensor(context, device=parent_embeds.device, dtype=parent_embeds.dtype)
            if context.ndim == 2:
                # [B, Ctx] -> broadcast per parent
                context = context.unsqueeze(1).expand(b, p, -1)
            if context.ndim != 3 or context.shape[0] != b or context.shape[1] != p:
                raise ValueError(f"context must be [B,Ctx] or [B,P,Ctx], got {tuple(context.shape)}")
            context = context.to(device=parent_embeds.device, dtype=parent_embeds.dtype)
            feat = torch.cat([feat, self.context_proj(context.reshape(b * p, -1))], dim=-1)

        logits = self.mlp(feat).reshape(b, p)
        return torch.sigmoid(logits)
