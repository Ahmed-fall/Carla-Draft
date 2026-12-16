"""Matched-budget token-reduction baselines (APT, LoFi, ToMe) running on M5's SimLingo adapter.

The ViT runs unchanged; the reduction acts on its LLM image tokens ([n_tiles, g*g, C]) and the reduced
tokens are spliced into the prompt exactly like ``RandomSplitAdapter``. All three methods are
deterministic, so the prompt's ``<IMG_CONTEXT>`` slot count (``n_kept``) is fixed at construction and
``split_mask`` arguments are ignored. ``last_reduction`` holds the most recent ``Reduction``.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch

from drivesplit.calibration.reduction import (
    Reduction, apt_reduce, lofi_reduce, n_kept_exact, n_kept_merge, tome_reduce,
)
from drivesplit.causal.adapters.random_split import IMG_CONTEXT
from drivesplit.causal.adapters.simlingo_adapter import SimLingoAdapter


class ReducingAdapter(SimLingoAdapter):
    name = "reducing"
    required_cfg: Tuple[str, ...] = ()  # keys of cfg["calibration"]["baselines"] this method needs

    def __init__(self, model: Any, tokenizer: Any, get_conv_template: Any, *, rho: float,
                 cfg: Optional[dict] = None, num_image_tokens: int = 512, n_tiles: int = 2,
                 **kwargs: Any) -> None:
        self.full_tokens = int(num_image_tokens)
        self.n_tiles_ = int(n_tiles)
        per_tile = self.full_tokens // self.n_tiles_
        g = int(math.isqrt(per_tile))
        if g * g != per_tile or g % 2:
            raise ValueError(f"tokens per tile must be an even square, got {per_tile}")
        self.n_blocks = self.n_tiles_ * (g // 2) ** 2
        self.rho = float(rho)
        self.cfg = cfg or {}
        for key in self.required_cfg:
            if key not in self._baseline_cfg():
                raise ValueError(f"{self.name} needs cfg['calibration']['baselines']['{key}'] (config.yaml)")
        self.last_reduction: Optional[Reduction] = None
        super().__init__(model, tokenizer, get_conv_template, num_image_tokens=self._slots(),
                         n_tiles=n_tiles, **kwargs)

    # ------------------------------------------------------------------ subclass hooks
    def n_kept(self) -> int:
        raise NotImplementedError

    def reduce(self, feats: torch.Tensor, tiles: torch.Tensor) -> Reduction:
        raise NotImplementedError

    def _slots(self) -> int:
        return self.n_kept()

    def _baseline_cfg(self) -> dict:
        return (self.cfg.get("calibration") or {}).get("baselines") or {}

    @classmethod
    def from_adapter(cls, base: SimLingoAdapter, *, rho: float, cfg: Optional[dict] = None) -> "ReducingAdapter":
        """Wrap the model of an already loaded vanilla adapter (no second copy of the weights)."""
        return cls(base.model, base.tokenizer, base.get_conv_template, rho=rho, cfg=cfg, device=base.device,
                   dtype=base.dtype, num_image_tokens=base.num_image_tokens, n_tiles=base.n_tiles,
                   max_new_tokens=base.max_new_tokens, route_as=base.route_as)

    @property
    def realized_rho(self) -> float:
        return self.num_image_tokens / self.full_tokens

    def _prompt_embeds(self, di: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        m = self.model
        enc = m.vision_model.image_encoder
        adaptor_dict = m.adaptors(di, inference=True)
        adaptor_dict = enc.replace_placeholder_tokens(  # target points only; images spliced below
            adaptor_dict=adaptor_dict, pixel_values=None,
            placeholder_values=di.prompt_inference.placeholder_values, wp_encoder=m.wp_encoder,
        )
        embeds = adaptor_dict["language_inputs"][0:1].clone()
        ids = adaptor_dict["language__ids"][0:1]
        pv = di.camera_images
        bs, t, n_p, c, h, w = pv.shape
        tiles = pv.reshape(bs * t * n_p, c, h, w)  # the normalised pixels the ViT sees
        feats = enc.model.extract_feature(tiles)  # [n_tiles, g*g, C]
        red = self.reduce(feats, tiles)
        self.last_reduction = red
        kept = red.tokens
        sel = ids[0] == self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT)
        if int(sel.sum()) != kept.shape[0]:
            raise RuntimeError(f"prompt has {int(sel.sum())} image slots for {kept.shape[0]} tokens")
        embeds[0, sel] = embeds[0, sel] * 0.0 + kept.to(embeds.dtype)  # same splice as SimLingo
        return embeds, adaptor_dict["language_inputs_mask"][0:1]

    # the reductions are deterministic: a forced split_mask is ignored
    def generate(self, prep, *, rho: Optional[float] = None, split_mask: Any = None):
        return super().generate(prep)

    def teacher_force(self, prep, commentary=None, *, token_ids=None, append_eos: bool = True,
                      rho: Optional[float] = None, split_mask: Any = None):
        return super().teacher_force(prep, commentary, token_ids=token_ids, append_eos=append_eos)


class APTAdapter(ReducingAdapter):
    name = "apt"
    required_cfg = ("apt_entropy_bins",)

    def n_kept(self) -> int:
        return n_kept_merge(self.full_tokens, self.n_blocks, self.rho)

    def reduce(self, feats: torch.Tensor, tiles: torch.Tensor) -> Reduction:
        return apt_reduce(feats, tiles, self.rho, int(self._baseline_cfg()["apt_entropy_bins"]))


class LoFiAdapter(ReducingAdapter):
    name = "lofi"
    required_cfg = ("lofi_svd_rank",)

    def n_kept(self) -> int:
        return n_kept_exact(self.full_tokens, self.rho)

    def reduce(self, feats: torch.Tensor, tiles: torch.Tensor) -> Reduction:
        return lofi_reduce(feats, self.rho, int(self._baseline_cfg()["lofi_svd_rank"]))


class ToMeAdapter(ReducingAdapter):
    name = "tome"

    def n_kept(self) -> int:
        return n_kept_exact(self.full_tokens, self.rho)

    def reduce(self, feats: torch.Tensor, tiles: torch.Tensor) -> Reduction:
        return tome_reduce(feats, self.rho)


_ADAPTERS = {"apt": APTAdapter, "lofi": LoFiAdapter, "tome": ToMeAdapter}


def build_m4_adapter(name: str, base: SimLingoAdapter, rho: float, cfg: dict) -> SimLingoAdapter:
    if name not in _ADAPTERS:
        raise ValueError(f"unknown M4 adapter {name!r}; expected one of {sorted(_ADAPTERS)}")
    if rho == 1.0:
        return base
    return _ADAPTERS[name].from_adapter(base, rho=rho, cfg=cfg)
