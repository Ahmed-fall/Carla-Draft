"""Member 3: build the budget policy from config.yaml and save / load policy checkpoints.

Region encoders (``policy.encoder``):

* ``pixel_stats``: parameter-free image statistics per 56 px region (27-d). Runs anywhere; used for
  CPU verification and as the fallback before M2's embedder is merged.
* ``coarse28_mean``: per 56 px region, the mean of its four coarse ``E_c`` tokens on SimLingo's own
  InternViT patch embedding (docs/DECISIONS.md D1 section 2.4: ``patch_embedding(avg_pool2d(x, 2))``
  plus 2 x 2 average-pooled positions; 1024-d), i.e. exactly the tokens M2's pre-ViT encoder feeds
  the ViT for a merged region. Frozen and rebuilt from the loaded SimLingo, never stored. Replaces
  ``m2_internvit`` (D1 / FU-4).
* ``conv``: a trainable 56 px conv (interface tests only).

Checkpoints are plain ``torch.save`` dicts (format ``drivesplit-m3-policy/1``) holding the policy
weights (without frozen SimLingo encoder weights), the architecture, the dual variables, the prior
and training configs and the git commit, so a checkpoint is self-describing.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from drivesplit.policy.budget_policy import BudgetPolicy, ConvRegionEncoder, PixelStatsRegionEncoder
from drivesplit.policy.command_prior import CommandPriorConfig

CKPT_FORMAT = "drivesplit-m3-policy/1"
ENCODERS = ("pixel_stats", "coarse28_mean", "conv")
FROZEN_ENCODERS = ("coarse28_mean",)  # weights come from SimLingo, not the checkpoint


class Coarse28MeanRegionEncoder(nn.Module):
    """Mean of each 56 px region's four 28 px ``E_c`` tokens (D1 section 2.4), both tiles, frozen.

    ``E_c = patch_embedding(avg_pool2d(x, 2)) + pos_c`` with ``pos_c`` the 2 x 2 average of the fine
    32 x 32 position grid; the region token is the 2 x 2 mean of ``E_c``. Tiles are encoded
    separately (448 px each, as the ViT sees them) and laid out left to right on the canvas grid.
    """

    def __init__(self, vision_model: Any, *, tile_px: int = 448, region_px: int = 56) -> None:
        super().__init__()
        emb = vision_model.embeddings
        self.patch_embedding = emb.patch_embedding
        self.patch_px = int(self.patch_embedding.kernel_size[0])
        self.tile_px = int(tile_px)
        self.region_px = int(region_px)
        if self.tile_px % self.region_px or self.region_px != 4 * self.patch_px:
            raise ValueError(f"need region_px = 4 x patch ({self.patch_px}) dividing tile_px {self.tile_px}")
        g = self.tile_px // self.patch_px  # 32 fine patches per side
        with torch.no_grad():
            pos_f = emb._get_pos_embed(emb.position_embedding[:, 1:], g, g)  # [1, g*g, C]
            pos_c = F.avg_pool2d(pos_f.transpose(1, 2).reshape(1, -1, g, g).float(), 2)  # [1, C, g/2, g/2]
        self.register_buffer("pos_c", pos_c, persistent=False)
        self.out_dim = int(pos_c.shape[1])
        for p in self.patch_embedding.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, canvas: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        b, c, h, w = canvas.shape
        if h != self.tile_px or w % self.tile_px:
            raise ValueError(f"canvas must be [B, 3, {self.tile_px}, T*{self.tile_px}], got {tuple(canvas.shape)}")
        t = w // self.tile_px
        tiles = canvas.reshape(b, c, h, t, self.tile_px).permute(0, 3, 1, 2, 4).reshape(b * t, c, h, self.tile_px)
        weight = self.patch_embedding.weight
        e_c = self.patch_embedding(F.avg_pool2d(tiles.to(weight.dtype), 2)).float() + self.pos_c  # [bT, C, 16, 16]
        reg = F.avg_pool2d(e_c, 2)  # [bT, C, 8, 8]: mean of each region's 4 coarse tokens
        rows, cols = reg.shape[-2:]
        reg = reg.reshape(b, t, self.out_dim, rows, cols).permute(0, 3, 1, 4, 2)  # [b, rows, T, cols, C]
        return reg.reshape(b, rows * t * cols, self.out_dim), (int(rows), int(t * cols))


def find_internvit(simlingo_model: Any) -> Any:
    """SimLingo DrivingModel -> InternVL's ``vision_model`` (InternVisionModel)."""
    paths = ("vision_model.image_encoder.model.vision_model", "vision_model.model.vision_model", "vision_model")
    for path in paths:
        obj = simlingo_model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if hasattr(obj, "embeddings"):
            return obj
    raise AttributeError("could not find InternViT (an object with .embeddings) inside the SimLingo model")


def build_region_encoder(kind: str, *, simlingo_model: Any = None, region_px: int = 56, bins: int = 16) -> nn.Module:
    if kind == "pixel_stats":
        return PixelStatsRegionEncoder(region_px=region_px, bins=bins)
    if kind == "conv":
        return ConvRegionEncoder(out_dim=64, region_px=region_px)
    if kind == "coarse28_mean":
        if simlingo_model is None:
            raise ValueError("encoder 'coarse28_mean' needs the loaded SimLingo model")
        return Coarse28MeanRegionEncoder(find_internvit(simlingo_model), region_px=region_px)
    if kind == "m2_internvit":
        raise ValueError("encoder 'm2_internvit' was replaced by 'coarse28_mean' (docs/DECISIONS.md D1, FU-4)")
    raise ValueError(f"unknown encoder {kind!r}; known: {ENCODERS}")


def policy_arch_from_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    pol = cfg.get("policy", {})
    pat = cfg.get("patchifier", {})
    return {
        "encoder": str(pol.get("encoder", "pixel_stats")),
        "head_dim": int(pol.get("head_dim", pat.get("decision_head_dim", 192))),
        "num_heads": int(pol.get("num_heads", pat.get("decision_head_heads", 4))),
        "num_layers": int(pol.get("num_layers", pat.get("decision_head_layers", 2))),
        "budget_offset": bool(pol.get("budget_offset", True)),
        "n_freq": int(pol.get("n_freq", 4)),
        "base_num_tokens": int(cfg.get("vision", {}).get("base_num_tokens", 512)),
        "region_px": int(pol.get("region_px", 56)),
        "entropy_bins": int(cfg.get("calibration", {}).get("baselines", {}).get("apt_entropy_bins", 16)),
    }


def build_policy(arch: Dict[str, Any], *, in_dim: Optional[int] = None, encoder: Optional[nn.Module] = None,
                 simlingo_model: Any = None, base_head: Optional[nn.Module] = None) -> BudgetPolicy:
    if encoder is None and arch.get("encoder"):
        encoder = build_region_encoder(arch["encoder"], simlingo_model=simlingo_model,
                                       region_px=int(arch.get("region_px", 56)), bins=int(arch.get("entropy_bins", 16)))
    dim = int(in_dim if in_dim is not None else getattr(encoder, "out_dim", 0))
    if dim <= 0:
        raise ValueError("cannot infer the policy input dimension; pass in_dim")
    return BudgetPolicy(in_dim=dim, base_num_tokens=int(arch["base_num_tokens"]), head_dim=int(arch["head_dim"]),
                        num_heads=int(arch["num_heads"]), num_layers=int(arch["num_layers"]), base_head=base_head,
                        encoder=encoder, budget_offset=bool(arch["budget_offset"]), n_freq=int(arch["n_freq"]))


def prior_cfg_from_cfg(cfg: Dict[str, Any]) -> CommandPriorConfig:
    return CommandPriorConfig.from_cfg(cfg.get("policy", {}).get("prior"))


def save_checkpoint(path: Union[str, Path], policy: BudgetPolicy, arch: Dict[str, Any], *,
                    duals: Optional[Dict[str, Any]] = None, prior_cfg: Optional[CommandPriorConfig] = None,
                    train_cfg: Optional[Dict[str, Any]] = None, extra: Optional[Dict[str, Any]] = None) -> Path:
    from drivesplit.utils.git_info import get_git_commit, is_git_dirty

    state = {k: v for k, v in policy.state_dict().items()
             if not (arch.get("encoder") in FROZEN_ENCODERS and k.startswith("encoder."))}
    payload = {
        "format": CKPT_FORMAT, "arch": dict(arch), "in_dim": policy.in_dim, "policy_state": state,
        "duals": duals, "prior_cfg": None if prior_cfg is None else prior_cfg.to_dict(), "train_cfg": train_cfg,
        "git_commit": get_git_commit(), "git_dirty": is_git_dirty(),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "extra": extra or {},
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    return out


def load_checkpoint(path: Union[str, Path], *, simlingo_model: Any = None, encoder: Optional[nn.Module] = None,
                    map_location: Any = "cpu") -> Tuple[BudgetPolicy, Dict[str, Any]]:
    payload = torch.load(Path(path), map_location=map_location)
    if payload.get("format") != CKPT_FORMAT:
        raise ValueError(f"{path}: not an M3 policy checkpoint (format {payload.get('format')!r})")
    policy = build_policy(payload["arch"], in_dim=int(payload["in_dim"]), encoder=encoder, simlingo_model=simlingo_model)
    missing, unexpected = policy.load_state_dict(payload["policy_state"], strict=False)
    missing = [k for k in missing if not k.startswith("encoder.")]
    if missing or unexpected:
        raise RuntimeError(f"{path}: state mismatch (missing {missing}, unexpected {unexpected})")
    return policy.eval(), payload
