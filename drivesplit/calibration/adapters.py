"""Matched-budget token-reduction baselines (APT, LoFi, ToMe) running on M5's SimLingo adapter.

The ViT runs unchanged; the reduction acts on its LLM image tokens ([n_tiles, g*g, C]) and the reduced
tokens are spliced into the prompt exactly like ``RandomSplitAdapter``. All three methods are
deterministic, so the prompt's ``<IMG_CONTEXT>`` slot count (``n_kept``) is fixed at construction and
``split_mask`` arguments are ignored. ``last_reduction`` holds the most recent ``Reduction``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import torch

from drivesplit.calibration.log_bias import LogBiasAdapter
from drivesplit.calibration.reduction import (
    Reduction,
    apt_reduce,
    lofi_reduce,
    n_kept_exact,
    n_kept_merge,
    tome_reduce,
)
from drivesplit.causal.adapters.random_split import (
    IMG_CONTEXT,
    RandomSplitAdapter,
    merge_count,
)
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
        g = math.isqrt(per_tile)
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
    def from_adapter(cls, base: SimLingoAdapter, *, rho: float, cfg: Optional[dict] = None,
                     **kwargs) -> ReducingAdapter:
        """Wrap the model of an already loaded vanilla adapter (no second copy of the weights)."""
        return cls(base.model, base.tokenizer, base.get_conv_template, rho=rho, cfg=cfg, device=base.device,
                   dtype=base.dtype, num_image_tokens=base.num_image_tokens, n_tiles=base.n_tiles,
                   max_new_tokens=base.max_new_tokens, route_as=base.route_as, **kwargs)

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
        red = self._encode_tiles(enc, tiles)
        self.last_reduction = red
        kept = red.tokens
        sel = ids[0] == self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT)
        if int(sel.sum()) != kept.shape[0]:
            raise RuntimeError(f"prompt has {int(sel.sum())} image slots for {kept.shape[0]} tokens")
        embeds[0, sel] = embeds[0, sel] * 0.0 + kept.to(embeds)  # same splice as SimLingo
        return embeds, adaptor_dict["language_inputs_mask"][0:1]

    def _encode_tiles(self, encoder, tiles):
        return self.reduce(encoder.model.extract_feature(tiles), tiles)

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


@dataclass(frozen=True)
class SplitEncoding:
    """Output of the trained SPLIT backend at the SimLingo language boundary."""

    tokens: torch.Tensor
    area_k: torch.Tensor
    n_tokens_vit: int


class DriveSplitAdapter(ReducingAdapter):
    """Feed integrated SPLIT tokens into SimLingo under an exact merge budget."""

    def __init__(self, *args, backend, command_aware, seed, **kwargs):
        self.backend = backend
        self.command_aware = command_aware
        self.name = "drivesplit" if command_aware else "split_route_only"
        self.seed = seed
        self._active_mask = None
        super().__init__(*args, **kwargs)
        self.n_merged = merge_count(self.full_tokens, self.n_blocks, self.rho)

    def n_kept(self):
        return n_kept_merge(self.full_tokens, self.n_blocks, self.rho)

    def _check_mask(self, mask):
        if isinstance(mask, torch.Tensor):
            mask = mask.detach().cpu().numpy()
        mask = np.asarray(mask)
        if (mask.dtype != np.bool_ or mask.shape != (self.n_blocks,)
                or np.count_nonzero(mask) != self.n_merged):
            raise ValueError(f"{self.name} requires {self.n_blocks} Boolean mask entries "
                             f"with exactly {self.n_merged} merged blocks")
        return mask

    @torch.no_grad()
    def free_mask(self, prep, salt=0):
        command = None
        if self.command_aware:
            if prep.navigation is None:
                raise ValueError("Command-aware DriveSPLIT needs the current navigation command")
            command = prep.navigation[0]
        tiles = prep.pixel_values[0, 0].to(device=self.device, dtype=self.dtype)
        mask = self.backend.select_mask(tiles, speed=prep.speed_rounded, target_points=prep.target_points,
                                        command=command, rho=self.rho, frame_id=prep.frame_id,
                                        seed=self.seed, salt=salt)
        return self._check_mask(mask).copy()

    def _encode_tiles(self, encoder, tiles):
        encoded = self.backend.encode(tiles, self._active_mask)
        if encoded.tokens.ndim != 2 or encoded.tokens.shape != (
            self.num_image_tokens, self.model.adaptors.language.embed_tokens.weight.shape[-1]
        ):
            raise ValueError(f"{self.name} backend returned incompatible SimLingo token dimensions")
        area = encoded.area_k
        if (area.shape != (self.num_image_tokens,) or not torch.all((area == 1) | (area == 4))
                or int(area.sum()) != self.full_tokens):
            raise ValueError(f"{self.name} backend must return one relative token area per image slot")
        if encoded.n_tokens_vit <= 0:
            raise ValueError(f"{self.name} backend must report its ViT token count")
        self._n_tokens_vit = encoded.n_tokens_vit
        return Reduction(encoded.tokens, area, self._active_mask)

    def _run_with_mask(self, fn, prep, *args, rho=None, split_mask=None, **kwargs):
        if rho is not None and rho != self.rho:
            raise ValueError("Build a new DriveSPLIT adapter to change the fixed prompt budget")
        mask = self.free_mask(prep) if split_mask is None else self._check_mask(split_mask)
        self._active_mask = mask
        try:
            return fn(replace(prep, split_mask=mask), *args, **kwargs)
        finally:
            self._active_mask = None

    def _rollout(self, action, text, ids, eos, prep):
        return replace(super()._rollout(action, text, ids, eos, prep), n_tokens_vit=self._n_tokens_vit)

    def generate(self, prep, *, rho=None, split_mask=None):
        return self._run_with_mask(super().generate, prep, rho=rho, split_mask=split_mask)

    def teacher_force(self, prep, commentary=None, *, token_ids=None, append_eos=True, rho=None, split_mask=None):
        return self._run_with_mask(super().teacher_force, prep, commentary, token_ids=token_ids,
                                   append_eos=append_eos, rho=rho, split_mask=split_mask)


SPLIT_METHODS = ("split_route_only", "drivesplit", "drivesplit+logbias")


def load_split_backend(base, cfg):
    """Instantiate the integrated model with the factory supplied alongside its checkpoint."""
    checkpoint = cfg["vision"].get("checkpoint_path")
    factory = cfg["calibration"]["final"].get("split_backend_factory")
    if not checkpoint or not factory:
        raise ValueError("SPLIT evaluation requires vision.checkpoint_path and calibration.final.split_backend_factory")
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Trained SPLIT checkpoint is missing: {path}")
    module, sep, function = factory.partition(":")
    if not sep or not module or not function:
        raise ValueError("calibration.final.split_backend_factory must be module:function")
    return getattr(import_module(module), function)(base=base, cfg=cfg, checkpoint_path=path)


_ADAPTERS = {"apt": APTAdapter, "lofi": LoFiAdapter, "tome": ToMeAdapter}
M4_METHODS = (*_ADAPTERS, "apt+logbias", "tome+logbias", "random_split+logbias", "lofi+logbias", *SPLIT_METHODS)


def build_m4_adapter(name: str, base: SimLingoAdapter, rho: float, cfg: dict, *, seed: int = 42, split_backend=None):
    method, suffix, bias = name.partition("+")
    if name in SPLIT_METHODS:
        backend = split_backend if split_backend is not None else load_split_backend(base, cfg)
        adapter = DriveSplitAdapter.from_adapter(base, rho=rho, cfg=cfg, backend=backend,
                                                 command_aware=method == "drivesplit", seed=seed)
        return LogBiasAdapter(adapter) if bias else adapter
    if method not in (*_ADAPTERS, "vanilla", "random_split") or (suffix and bias != "logbias"):
        raise ValueError(f"unknown M4 adapter {name!r}")
    if method == "vanilla" or rho == 1.0:
        return base
    if method == "random_split":
        adapter = RandomSplitAdapter.from_adapter(base, rho=rho, seed=seed)
    else:
        adapter = _ADAPTERS[method].from_adapter(base, rho=rho, cfg=cfg)
    return LogBiasAdapter(adapter) if bias else adapter
