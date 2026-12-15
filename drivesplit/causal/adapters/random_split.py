"""Random-split stub (handoff Phase 1 item 4): the matched-rho control for SPLIT.

SimLingo's vision encoder is run unchanged; its 2 x 256 LLM image tokens (16 x 16 per tile, raster
order) are then reduced by averaging randomly chosen non-overlapping 2 x 2 blocks into one token.
With m merged blocks the LLM sees 512 - 3m image tokens, so rho in [0.25, 1] is matched to within
one block (realised rho is logged). The merge mask is this model's ``split_mask``:

* drawn per frame from ``default_rng([seed, crc32(frame_id), salt])`` in ``prepare_tiles``
  (salt 0), so every input built for the same frame gets the same mask;
* ``generate`` / ``teacher_force`` accept ``split_mask=`` to force a mask (mask_held: the clean
  frame's mask; mask_free: a fresh draw with another salt via ``draw_mask``).

A merged token sits at its block's top-left raster position. The stub saves no ViT compute (the
encoder still sees every patch); n_tokens_vit is logged as 4 x n_tokens_llm (one LLM token =
2 x 2 ViT patches after pixel shuffle), so realised rho is the same in both spaces. At rho = 1 the
output is bit-identical to vanilla SimLingo (tested).
"""

from __future__ import annotations

import dataclasses
import math
import zlib
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import torch

from drivesplit.causal.adapters.base import Prepared, Rollout
from drivesplit.causal.adapters.simlingo_adapter import SimLingoAdapter

IMG_CONTEXT = "<IMG_CONTEXT>"


def merge_count(full_tokens: int, n_blocks: int, rho: float) -> int:
    """Number of 2x2 blocks to merge so that full - 3m is closest to rho * full."""
    if not 0.0 < rho <= 1.0:
        raise ValueError(f"rho must be in (0, 1], got {rho}")
    min_rho = (full_tokens - 3 * n_blocks) / full_tokens
    if rho < min_rho - 1e-9:
        raise ValueError(f"rho={rho} below what 2x2 merging can reach ({min_rho:.3f})")
    m = int(round((full_tokens - rho * full_tokens) / 3.0))
    return max(0, min(n_blocks, m))


def merge_tokens(feats: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
    """feats [n_tiles, g*g, C] (raster per tile), mask [n_tiles * (g/2)^2] -> [n_kept, C]."""
    n_tiles, n, c = feats.shape
    g = int(math.isqrt(n))
    if g * g != n or g % 2:
        raise ValueError(f"tokens per tile must be an even square, got {n}")
    half = g // 2
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (n_tiles * half * half,):
        raise ValueError(f"mask must have {n_tiles * half * half} entries, got {mask.shape}")
    out: List[torch.Tensor] = []
    for t in range(n_tiles):
        grid = feats[t].reshape(g, g, c)
        for r in range(g):
            for col in range(g):
                b = t * half * half + (r // 2) * half + (col // 2)
                if not mask[b]:
                    out.append(grid[r, col])
                elif r % 2 == 0 and col % 2 == 0:
                    out.append(grid[r:r + 2, col:col + 2].reshape(4, c).mean(dim=0))
    return torch.stack(out)


class RandomSplitAdapter(SimLingoAdapter):
    name = "random_split"

    def __init__(self, model: Any, tokenizer: Any, get_conv_template: Any, *, rho: float, seed: int = 42,
                 num_image_tokens: int = 512, n_tiles: int = 2, **kwargs: Any) -> None:
        self.full_tokens = int(num_image_tokens)
        per_tile = self.full_tokens // int(n_tiles)
        g = int(math.isqrt(per_tile))
        if g * g != per_tile or g % 2:
            raise ValueError(f"tokens per tile must be an even square, got {per_tile}")
        self.n_blocks = int(n_tiles) * (g // 2) ** 2
        self.rho = float(rho)
        self.seed = int(seed)
        self.n_merged = merge_count(self.full_tokens, self.n_blocks, self.rho)
        super().__init__(model, tokenizer, get_conv_template, num_image_tokens=self.full_tokens - 3 * self.n_merged,
                         n_tiles=n_tiles, **kwargs)
        self._mask: Optional[np.ndarray] = None

    @classmethod
    def from_adapter(cls, base: SimLingoAdapter, *, rho: float, seed: int = 42) -> "RandomSplitAdapter":
        """Wrap the model of an already loaded vanilla adapter (no second copy of the weights)."""
        return cls(base.model, base.tokenizer, base.get_conv_template, rho=rho, seed=seed, device=base.device,
                   dtype=base.dtype, num_image_tokens=base.num_image_tokens, n_tiles=base.n_tiles,
                   max_new_tokens=base.max_new_tokens, route_as=base.route_as)

    @property
    def realized_rho(self) -> float:
        return self.num_image_tokens / self.full_tokens

    def draw_mask(self, frame_id: str, salt: int = 0) -> np.ndarray:
        rng = np.random.default_rng([self.seed, zlib.crc32(frame_id.encode("utf-8")), int(salt)])
        mask = np.zeros(self.n_blocks, dtype=bool)
        mask[rng.choice(self.n_blocks, size=self.n_merged, replace=False)] = True
        return mask

    def free_mask(self, prep: Prepared, salt: int) -> np.ndarray:
        """mask_free: the mask this policy would pick for a changed input. A random policy ignores
        the image, so this is just another draw (salt != 0) for the same frame."""
        return self.draw_mask(prep.frame_id, salt)

    def _check_mask(self, mask: Any) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.n_blocks,) or int(mask.sum()) != self.n_merged:
            raise ValueError(f"split_mask must have {self.n_blocks} entries with {self.n_merged} merged blocks")
        return mask

    def prepare_tiles(self, frame_id: str, tiles: torch.Tensor, **kwargs: Any) -> Prepared:
        prep = super().prepare_tiles(frame_id, tiles, **kwargs)
        return dataclasses.replace(prep, split_mask=self.draw_mask(frame_id))

    # the base class calls _prompt_embeds(di); the mask for that call is set by generate/teacher_force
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
        feats = enc.model.extract_feature(pv.reshape(bs * t * n_p, c, h, w))  # [n_tiles, 256, C]
        kept = merge_tokens(feats, self._mask)
        sel = ids[0] == self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT)
        if int(sel.sum()) != kept.shape[0]:
            raise RuntimeError(f"prompt has {int(sel.sum())} image slots for {kept.shape[0]} tokens")
        embeds[0, sel] = embeds[0, sel] * 0.0 + kept.to(embeds.dtype)  # same splice as SimLingo
        return embeds, adaptor_dict["language_inputs_mask"][0:1]

    def _with_mask(self, prep: Prepared, split_mask: Any) -> Prepared:
        mask = self._check_mask(prep.split_mask if split_mask is None else split_mask)
        self._mask = mask
        return dataclasses.replace(prep, split_mask=mask)

    def _rollout(self, action, text, ids, eos, prep) -> Rollout:
        r = super()._rollout(action, text, ids, eos, prep)
        return dataclasses.replace(r, n_tokens_vit=4 * self.num_image_tokens)

    def generate(self, prep: Prepared, *, rho: Optional[float] = None, split_mask: Any = None) -> Rollout:
        return super().generate(self._with_mask(prep, split_mask))

    def teacher_force(self, prep: Prepared, commentary: Optional[str] = None, *,
                      token_ids: Optional[Sequence[int]] = None, append_eos: bool = True,
                      rho: Optional[float] = None, split_mask: Any = None) -> Rollout:
        return super().teacher_force(self._with_mask(prep, split_mask), commentary, token_ids=token_ids,
                                     append_eos=append_eos)
