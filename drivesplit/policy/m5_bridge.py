"""Member 3 <-> Member 5: run SimLingo with token merges chosen by the M3 budget policy.

M2's pre-ViT path is not yet wired into SimLingo end to end (M2 report, section 6.5), so the policy is
evaluated, and trained, on real SimLingo through M5's post-ViT emulation: SimLingo's vision encoder runs
unchanged and 2 x 2 blocks of its 512 LLM image tokens are averaged into one token
(``drivesplit.causal.adapters.random_split.merge_tokens``). A merged block is exactly one 56 px region
of the policy, so the policy's keep mask maps one to one onto M5's ``split_mask`` (tile-major,
True = merged; ``geometry.canvas_to_tile_major``). This measures the *selection* quality of the
policy on the real model; ViT compute savings come only with M2's pre-ViT encoder (design.md D.10).

* ``PolicyMaskAdapter``: any mask, any token count (dynamic ``threshold`` mode, PPO rewards). The
  prompt is rebuilt with the matching number of ``<IMG_CONTEXT>`` slots when the count changes.
* ``PolicySplitAdapter``: drop-in for M5's ``RandomSplitAdapter`` in the Phase-1 grid (exact budget,
  same ``n_merged``), with ``free_mask`` recomputing the policy on the intervened input, which is
  what ``mask_free`` means for a SPLIT policy (M5 metrics.md C.3). Use it through
  ``m5_cell_adapter_factory`` and M5's ``run_grid.main(cell_adapter_factory=...)``.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Optional

import numpy as np
import torch

from drivesplit.causal.adapters.base import Prepared
from drivesplit.causal.adapters.random_split import IMG_CONTEXT, RandomSplitAdapter
from drivesplit.causal.adapters.simlingo_adapter import SimLingoAdapter
from drivesplit.policy.budget_policy import BudgetPolicy, tiles_to_canvas
from drivesplit.policy.command_prior import (
    DEFAULT_PRIOR_CFG,
    CommandPriorConfig,
    build_command_prior,
    dist_to_command_from_target,
)
from drivesplit.policy.geometry import RegionGrid, canvas_to_tile_major


def block_grid(num_image_tokens: int, n_tiles: int) -> RegionGrid:
    """Grid of 2 x 2 LLM-token blocks over the tiles (8 x 16 for SimLingo's 512 tokens, 2 tiles)."""
    per_tile = int(num_image_tokens) // int(n_tiles)
    g = int(math.isqrt(per_tile))
    if g * g != per_tile or g % 2:
        raise ValueError(f"tokens per tile must be an even square, got {per_tile}")
    return RegionGrid(rows=g // 2, cols=int(n_tiles) * (g // 2), n_tiles=int(n_tiles))


def _rebuild(adapter: SimLingoAdapter, prep: Prepared) -> Prepared:
    nav = prep.navigation
    return SimLingoAdapter.prepare_tiles(
        adapter, prep.frame_id, prep.pixel_values[0, 0], speed=prep.speed_rounded,
        target_point=prep.target_points[0], target_point_next=prep.target_points[1],
        command=None if nav is None else nav[0], next_command=None if nav is None else nav[1],
    )


def image_slots(adapter: SimLingoAdapter, prep: Prepared) -> int:
    return int((prep.prompt_ids == adapter.tokenizer.convert_tokens_to_ids(IMG_CONTEXT)).sum().item())


class PolicyMaskAdapter(RandomSplitAdapter):
    """SimLingo with an arbitrary tile-major merge mask (``True`` = merged block)."""

    name = "m3_policy_mask"

    def __init__(self, model: Any, tokenizer: Any, get_conv_template: Any, **kwargs: Any) -> None:
        super().__init__(model, tokenizer, get_conv_template, rho=1.0, seed=0, **kwargs)

    @classmethod
    def from_adapter(cls, base: SimLingoAdapter, **_: Any) -> "PolicyMaskAdapter":
        return cls(base.model, base.tokenizer, base.get_conv_template, device=base.device, dtype=base.dtype,
                   num_image_tokens=getattr(base, "full_tokens", base.num_image_tokens), n_tiles=base.n_tiles,
                   max_new_tokens=base.max_new_tokens, route_as=base.route_as)

    def prepare_tiles(self, frame_id: str, tiles: torch.Tensor, **kwargs: Any) -> Prepared:
        self.num_image_tokens = self.full_tokens
        prep = SimLingoAdapter.prepare_tiles(self, frame_id, tiles, **kwargs)
        return dataclasses.replace(prep, split_mask=np.zeros(self.n_blocks, dtype=bool))

    def _check_mask(self, mask: Any) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.n_blocks,):
            raise ValueError(f"split_mask must have {self.n_blocks} entries, got {mask.shape}")
        return mask

    def _with_mask(self, prep: Prepared, split_mask: Any) -> Prepared:
        raw = prep.split_mask if split_mask is None else split_mask
        mask = self._check_mask(np.zeros(self.n_blocks, dtype=bool) if raw is None else raw)
        self.num_image_tokens = self.full_tokens - 3 * int(mask.sum())
        if image_slots(self, prep) != self.num_image_tokens:
            prep = _rebuild(self, prep)
        self._mask = mask
        return dataclasses.replace(prep, split_mask=mask)


def policy_merge_mask(policy: BudgetPolicy, prep: Prepared, rho: float, grid: RegionGrid, *, mode: str = "exact",
                      n_keep: Optional[int] = None, prior_cfg: CommandPriorConfig = DEFAULT_PRIOR_CFG) -> np.ndarray:
    """Tile-major merge mask (True = merged) chosen by ``policy`` for one prepared SimLingo input."""
    if policy.encoder is None:
        raise ValueError("the policy needs a region encoder to run on SimLingo tiles")
    device = next(policy.parameters()).device
    canvas = tiles_to_canvas(prep.pixel_values[0, 0][None].to(device=device, dtype=torch.float32))
    with torch.no_grad():
        tokens, (rows, cols) = policy.encoder(canvas)
        if (rows, cols) != (grid.rows, grid.cols):
            raise ValueError(f"encoder grid {(rows, cols)} does not match the merge-block grid {(grid.rows, grid.cols)}")
        nav = prep.navigation
        command = 0 if nav is None else int(nav[0])
        dist = dist_to_command_from_target(prep.target_points[0])
        prior = build_command_prior(prep.speed_rounded, command, dist, grid=grid, cfg=prior_cfg)
        out = policy(tokens, rho=float(rho), v_ego_mps=float(prep.speed_rounded), command=command,
                     prior=torch.as_tensor(prior, device=device)[None], grid_hw=(rows, cols))
        if n_keep is not None:
            keep = torch.zeros(grid.n_regions, dtype=torch.bool)
            if n_keep > 0:
                keep[torch.topk(out.probs[0].cpu(), int(n_keep)).indices] = True
        else:
            keep = policy.decide(out, float(rho), mode=mode)[0].cpu()
    return canvas_to_tile_major(~keep.numpy(), grid)


class PolicySplitAdapter(RandomSplitAdapter):
    """M5 grid model whose exact-budget merge mask comes from the M3 policy."""

    name = "m3_policy"

    def __init__(self, model: Any, tokenizer: Any, get_conv_template: Any, *, policy: BudgetPolicy, rho: float,
                 prior_cfg: CommandPriorConfig = DEFAULT_PRIOR_CFG, **kwargs: Any) -> None:
        super().__init__(model, tokenizer, get_conv_template, rho=rho, seed=0, **kwargs)
        self.policy = policy.eval()
        self.prior_cfg = prior_cfg
        self.grid = block_grid(self.full_tokens, self.n_tiles)

    @classmethod
    def from_adapter(cls, base: SimLingoAdapter, *, policy: BudgetPolicy, rho: float, seed: int = 42,
                     prior_cfg: CommandPriorConfig = DEFAULT_PRIOR_CFG) -> "PolicySplitAdapter":
        return cls(base.model, base.tokenizer, base.get_conv_template, policy=policy, rho=rho, prior_cfg=prior_cfg,
                   device=base.device, dtype=base.dtype, num_image_tokens=base.num_image_tokens,
                   n_tiles=base.n_tiles, max_new_tokens=base.max_new_tokens, route_as=base.route_as)

    def policy_mask(self, prep: Prepared) -> np.ndarray:
        return policy_merge_mask(self.policy, prep, self.rho, self.grid, n_keep=self.n_blocks - self.n_merged,
                                 prior_cfg=self.prior_cfg)

    def prepare_tiles(self, frame_id: str, tiles: torch.Tensor, **kwargs: Any) -> Prepared:
        prep = SimLingoAdapter.prepare_tiles(self, frame_id, tiles, **kwargs)
        return dataclasses.replace(prep, split_mask=self.policy_mask(prep))

    def draw_mask(self, frame_id: str, salt: int = 0) -> np.ndarray:
        raise NotImplementedError("the M3 policy mask depends on the input; use prepare_tiles / free_mask")

    def free_mask(self, prep: Prepared, salt: int) -> np.ndarray:
        """mask_free: the policy re-decides on the changed input (salt is irrelevant: no randomness)."""
        return self.policy_mask(prep)


def m5_cell_adapter_factory(policy: BudgetPolicy, *, prior_cfg: CommandPriorConfig = DEFAULT_PRIOR_CFG
                            ) -> Callable[[Any, Any], Any]:
    """``cell_adapter_factory`` for M5's ``run_grid.main``: vanilla cells stay vanilla, compressed cells
    get the M3 policy at the cell's rho (M5's random-split cells are replaced by the policy)."""

    def factory(base: Any, cell: Any) -> Any:
        if cell.model == "vanilla":
            return base
        return PolicySplitAdapter.from_adapter(base, policy=policy, rho=cell.rho, prior_cfg=prior_cfg)

    return factory
