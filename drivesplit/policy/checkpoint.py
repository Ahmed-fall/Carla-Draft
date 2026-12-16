"""Member 3: build the budget policy from config.yaml and save / load policy checkpoints.

Region encoders (``policy.encoder``):

* ``pixel_stats``: parameter-free image statistics per 56 px region (27-d). Runs anywhere; used for
  CPU verification and as the fallback before M2's embedder is merged.
* ``m2_internvit``: M2's ``InternViTMultiScalePatchEmbedder`` at 56 px on SimLingo's own InternViT
  patch embedding (1024-d), the pre-ViT features the plan's splitter is meant to read. Needs M2's
  ``drivesplit/vision/multiscale_embeddings.py`` (branch ``m2-patchifier``) and a loaded SimLingo.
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

from drivesplit.policy.budget_policy import BudgetPolicy, ConvRegionEncoder, PixelStatsRegionEncoder
from drivesplit.policy.command_prior import CommandPriorConfig

CKPT_FORMAT = "drivesplit-m3-policy/1"
ENCODERS = ("pixel_stats", "m2_internvit", "conv")


class InternViTRegionEncoder(nn.Module):
    """Frozen M2 multi-scale embedder at 56 px over the whole canvas (both tiles at once)."""

    def __init__(self, embedder: Any, region_px: int = 56) -> None:
        super().__init__()
        self.embedder = embedder
        self.region_px = int(region_px)
        self.out_dim = int(getattr(embedder, "embed_dim", 1024))
        for p in self.embedder.parameters():
            p.requires_grad_(False)

    def forward(self, canvas: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        dtype = next(self.embedder.parameters()).dtype
        tokens, hw = self.embedder.forward_patch_embeds(canvas.to(dtype=dtype), patch_size=self.region_px)
        return tokens.float(), (int(hw[0]), int(hw[1]))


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
    if kind == "m2_internvit":
        try:
            from drivesplit.vision.multiscale_embeddings import build_multiscale_embedder_from_vision_model
        except ImportError as exc:  # pragma: no cover - depends on M2's branch being merged
            raise ImportError("encoder 'm2_internvit' needs M2's drivesplit/vision/multiscale_embeddings.py "
                              "(branch m2-patchifier); use 'pixel_stats' until it is merged") from exc
        if simlingo_model is None:
            raise ValueError("encoder 'm2_internvit' needs the loaded SimLingo model")
        return InternViTRegionEncoder(build_multiscale_embedder_from_vision_model(find_internvit(simlingo_model)),
                                      region_px=region_px)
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
             if not (arch.get("encoder") == "m2_internvit" and k.startswith("encoder."))}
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
