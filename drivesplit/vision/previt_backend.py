"""DriveSPLIT pre-ViT backend for M4's ``DriveSplitAdapter`` (docs/DECISIONS.md D1, follow-up FU-3).

``calibration.final.split_backend_factory: "drivesplit.vision.previt_backend:build_backend"``.
M4's adapter calls ``build_backend(base=, cfg=, checkpoint_path=)`` once and then, per frame,

* ``select_mask(tiles, *, speed, target_points, command, rho, frame_id, seed, salt)`` (M3): the
  trained budget policy in ``exact`` mode. Returns the ``merged_mask`` convention every interface
  uses: ``np.ndarray[bool]`` of shape ``(128,)``, tile-major, True = merged, with exactly
  ``merge_count(512, 128, rho)`` True entries. ``command=None`` is route-only SPLIT (the corridor is
  steered through the target points); otherwise the command prior uses the distance SimLingo writes
  in its prompt, ``int(|target point|)`` (D3b). The decision is deterministic: probabilities are
  ranked on the CPU with a stable sort (ties to the lower canvas index), so ``frame_id``, ``seed``
  and ``salt`` do not change it. At rho = 1 nothing is merged (the dense reference).
* ``encode(tiles, merged_mask)`` (M2): ``encode_previt`` of D1 section 2.4, called as
  ``encode_previt(internvl, tiles, merged_mask) -> SplitEncoding``, where ``internvl`` is SimLingo's
  InternVL chat model (``model.vision_model.image_encoder.model``: ``extract_feature``,
  ``vision_model``, ``pixel_shuffle``, ``mlp1``). It lives in ``drivesplit/vision/sparse_encoder.py``
  (M2). Until it exists, ``encode`` raises ``NotImplementedError`` with that pointer; ``select_mask``
  works on its own.

``checkpoint_path`` (``vision.checkpoint_path``) is the M3 policy checkpoint written by
``python -m drivesplit.policy.run_train`` (``results/<run_id>/policy.pt``). Its region encoder is
rebuilt from the loaded SimLingo (``coarse28_mean``: SimLingo's own InternViT patch embedding, frozen),
so the checkpoint carries only the decision head, the conditioning and the critic.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import torch

from drivesplit.budget import merge_count

ENCODE_PREVIT = "drivesplit.vision.sparse_encoder.encode_previt"


def find_internvl(simlingo_model: Any) -> Any:
    """SimLingo ``DrivingModel`` -> InternVL chat model (the object M4's adapters call ``extract_feature`` on)."""
    try:
        return simlingo_model.vision_model.image_encoder.model
    except AttributeError as exc:
        raise AttributeError("expected SimLingo's DrivingModel (model.vision_model.image_encoder.model)") from exc


def m2_encode_previt() -> Optional[Callable[..., Any]]:
    """M2's ``encode_previt`` if it is on this branch, else None."""
    try:
        from drivesplit.vision import sparse_encoder
    except ImportError:  # pragma: no cover - sparse_encoder is on main
        return None
    return getattr(sparse_encoder, "encode_previt", None)


def _points(target_points: Any) -> Optional[list]:
    if target_points is None:
        return None
    if isinstance(target_points, torch.Tensor):
        target_points = target_points.detach().cpu().double().numpy()
    arr = np.asarray(target_points, dtype=np.float64).reshape(-1, 2)  # no float32 round trip
    return [(float(x), float(y)) for x, y in arr]


class PrevitBackend:
    """``select_mask`` (M3 policy) + ``encode`` (M2 ``encode_previt``) behind M4's ``DriveSplitAdapter``."""

    def __init__(self, internvl: Any = None, *, policy: Any = None, prior_cfg: Any = None,
                 full_tokens: int = 512, n_tiles: int = 2, encode_fn: Optional[Callable[..., Any]] = None) -> None:
        from drivesplit.policy.command_prior import DEFAULT_PRIOR_CFG

        per_tile = int(full_tokens) // int(n_tiles)
        g = math.isqrt(per_tile)
        if g * g != per_tile or g % 2:
            raise ValueError(f"tokens per tile must be an even square, got {per_tile}")
        self.internvl = internvl
        self.policy = None if policy is None else policy.eval()
        self.prior_cfg = prior_cfg or DEFAULT_PRIOR_CFG
        self.full_tokens = int(full_tokens)
        self.n_tiles = int(n_tiles)
        self.half = g // 2
        self.n_blocks = self.n_tiles * self.half * self.half
        self.encode_fn = encode_fn

    # ------------------------------------------------------------------ M3: which regions merge
    @torch.no_grad()
    def select_mask(self, tiles: torch.Tensor, *, speed: float, target_points: Any, command: Any, rho: float,
                    frame_id: str = "", seed: int = 0, salt: int = 0) -> np.ndarray:
        from drivesplit.policy.budget_policy import tiles_to_canvas
        from drivesplit.policy.command_prior import (
            build_command_prior,
            build_route_prior,
            command_id,
        )
        from drivesplit.policy.geometry import RegionGrid, canvas_to_tile_major

        if self.policy is None or self.policy.encoder is None:
            raise RuntimeError("select_mask needs a trained policy with a region encoder (build_backend loads one)")
        if tiles.ndim != 4 or tiles.shape[0] != self.n_tiles:
            raise ValueError(f"tiles must be [{self.n_tiles}, 3, H, W], got {tuple(tiles.shape)}")
        grid = RegionGrid(rows=self.half, cols=self.n_tiles * self.half, n_tiles=self.n_tiles)
        m = merge_count(self.full_tokens, self.n_blocks, float(rho))
        if m == 0:
            return np.zeros(self.n_blocks, dtype=bool)
        device = next(self.policy.parameters()).device
        canvas = tiles_to_canvas(tiles[None].to(device=device, dtype=torch.float32))
        tokens, hw = self.policy.encoder(canvas)
        if hw != (grid.rows, grid.cols):
            raise ValueError(f"policy encoder grid {hw} does not match the merge-block grid {(grid.rows, grid.cols)}")
        v = float(speed)
        tps = _points(target_points)
        if command is None:  # route-only SPLIT
            cmd = 0
            prior = build_route_prior(v, tps, grid=grid, cfg=self.prior_cfg)
        else:
            cmd = command_id(int(command))
            dist = float(int(math.hypot(*tps[0]))) if tps else None
            prior = build_command_prior(v, cmd, dist, grid=grid, cfg=self.prior_cfg)
        out = self.policy(tokens, rho=float(rho), v_ego_mps=v, command=cmd,
                          prior=torch.as_tensor(prior, device=device)[None], grid_hw=hw)
        probs = out.probs[0].detach().double().cpu().numpy()
        keep = np.zeros(grid.n_regions, dtype=bool)
        keep[np.argsort(-probs, kind="stable")[: grid.n_regions - m]] = True
        merged = canvas_to_tile_major(~keep, grid)
        assert int(merged.sum()) == m
        return merged.astype(bool, copy=True)

    # ------------------------------------------------------------------ M2: the pre-ViT encoding
    def encode(self, tiles: torch.Tensor, merged_mask: Any) -> Any:
        fn = self.encode_fn or m2_encode_previt()
        if fn is None:
            raise NotImplementedError(
                f"{ENCODE_PREVIT} is not on this branch yet (M2's part of FU-3, docs/DECISIONS.md D1 section 2.4). "
                "select_mask works; encode needs encode_previt(internvl, tiles, merged_mask) -> SplitEncoding")
        if self.internvl is None:
            raise RuntimeError("encode needs SimLingo's InternVL model (build_backend passes it)")
        return fn(self.internvl, tiles, merged_mask)


def build_backend(*, base: Any, cfg: dict, checkpoint_path: Union[str, Path],
                  encode_fn: Optional[Callable[..., Any]] = None) -> PrevitBackend:
    """Factory for ``calibration.final.split_backend_factory`` (M4's ``load_split_backend``)."""
    from drivesplit.policy.checkpoint import load_checkpoint, prior_cfg_from_cfg

    policy, payload = load_checkpoint(checkpoint_path, simlingo_model=base.model, map_location=base.device)
    policy.to(base.device)
    prior_cfg = prior_cfg_from_cfg(cfg)
    return PrevitBackend(find_internvl(base.model), policy=policy, prior_cfg=prior_cfg,
                         full_tokens=getattr(base, "full_tokens", base.num_image_tokens), n_tiles=base.n_tiles,
                         encode_fn=encode_fn)


def describe_mask(merged_mask: Sequence[bool]) -> dict:
    """Counts used in logs and the #11 hand-off: merged blocks, LLM tokens, realised rho."""
    m = int(np.count_nonzero(np.asarray(merged_mask, dtype=bool)))
    n_llm = 512 - 3 * m
    return {"merged_blocks": m, "n_tokens_llm": n_llm, "rho_realized": n_llm / 512}
