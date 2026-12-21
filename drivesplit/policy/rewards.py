"""Member 3: tasks the PPO-Lagrangian trainer optimises (observations + task reward).

A task serves frames as region tokens with their conditioning (speed, command, prior) and scores a
keep mask with a *task* reward (higher is better). The trainer adds the budget terms.

* ``SimLingoDriftTask`` (workstation): the reward is the negative waypoint drift of SimLingo under the
  policy's merges against dense SimLingo on the same frame, ``-(w_p ADE(q_p) + w_w ADE(q_w))``. This
  is the plan's offline action-drift metric turned into a reward; ViT and LLM stay frozen. Dense
  rollouts and region tokens are cached per frame. ``reward_mode="teacher_forced"`` (default) feeds
  dense SimLingo's own commentary ids and runs one forward (cheap, isolates the visual effect on the
  action); ``"generate"`` lets the compressed model write its own commentary (slower, closer to
  deployment). See design.md D.11.
* ``SyntheticHazardTask`` (CPU): reward = importance-weighted share of hazard area kept at 28 px
  (relevant hazards weight 1, off-path hazards ``irrelevant_weight``). Used to verify mechanics only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Protocol, Sequence, Tuple

import numpy as np
import torch

from drivesplit.policy.baselines import canvas_to_tiles, tile_major_entropy
from drivesplit.policy.budget_policy import PixelStatsRegionEncoder, tiles_to_canvas
from drivesplit.policy.command_prior import (
    DEFAULT_PRIOR_CFG,
    CommandPriorConfig,
    build_command_prior,
    dist_to_command_from_target,
)
from drivesplit.policy.geometry import SIMLINGO_GRID, RegionGrid, canvas_to_tile_major
from drivesplit.policy.synthetic import SyntheticFrame, frame_to_canvas_tensor, generate_frame


@dataclass
class FrameBatch:
    indices: np.ndarray
    frame_ids: List[str]
    region_tokens: torch.Tensor  # [B, N, D]
    grid_hw: Tuple[int, int]
    speed: torch.Tensor  # [B]
    command: torch.Tensor  # [B] long
    prior: torch.Tensor  # [B, N]
    extras: Dict[str, Any] = field(default_factory=dict)


class BudgetTask(Protocol):
    name: str
    grid: RegionGrid
    base_num_tokens: int
    feature_dim: int

    def __len__(self) -> int: ...

    def batch(self, indices: Sequence[int]) -> FrameBatch: ...

    def reward(self, batch: FrameBatch, keep: np.ndarray) -> np.ndarray: ...


# ----------------------------------------------------------------------------- synthetic (CPU)
class SyntheticHazardTask:
    name = "synthetic_hazard"

    def __init__(self, n_frames: int, *, seed: int = 42, grid: RegionGrid = SIMLINGO_GRID, base_num_tokens: int = 512,
                 prior_cfg: CommandPriorConfig = DEFAULT_PRIOR_CFG, irrelevant_weight: float = 0.2,
                 entropy_bins: int = 16, encode_batch: int = 32, keep_images: int = 0) -> None:
        self.grid = grid
        self.base_num_tokens = int(base_num_tokens)
        self.irrelevant_weight = float(irrelevant_weight)
        self.prior_cfg = prior_cfg
        self.encoder = PixelStatsRegionEncoder()
        self.feature_dim = self.encoder.out_dim
        frames: List[SyntheticFrame] = [generate_frame(i, seed, grid=grid, cfg=prior_cfg) for i in range(int(n_frames))]
        feats, ents = [], []
        with torch.no_grad():
            for s in range(0, len(frames), encode_batch):
                chunk = frames[s:s + encode_batch]
                canvas = torch.cat([frame_to_canvas_tensor(f.image) for f in chunk], dim=0)
                tok, hw = self.encoder(canvas)
                if hw != (grid.rows, grid.cols):
                    raise ValueError(f"encoder grid {hw} != task grid {(grid.rows, grid.cols)}")
                feats.append(tok)
                ents += [tile_major_entropy(canvas_to_tiles(c, grid.n_tiles), entropy_bins, 2 * grid.rows)
                         for c in canvas]
        self.tokens = torch.cat(feats, dim=0)
        self.entropy = np.stack(ents)  # [n_frames, n_regions] tile-major, M4's block_entropy (D5b)
        self.speed = torch.tensor([f.speed for f in frames], dtype=torch.float32)
        self.command = torch.tensor([f.command for f in frames], dtype=torch.long)
        self.dist = [f.dist_to_command for f in frames]
        self.prior = torch.as_tensor(np.stack([build_command_prior(f.speed, f.command, f.dist_to_command, grid=grid,
                                                                   cfg=prior_cfg) for f in frames]))
        self.frame_ids = [f.frame_id for f in frames]
        self.hazards = [f.hazards for f in frames]
        self.images = [f.image for f in frames[: int(keep_images)]]

    def __len__(self) -> int:
        return len(self.frame_ids)

    def batch(self, indices: Sequence[int]) -> FrameBatch:
        idx = np.asarray(indices, dtype=np.int64)
        t = torch.as_tensor(idx)
        return FrameBatch(indices=idx, frame_ids=[self.frame_ids[i] for i in idx], region_tokens=self.tokens[t],
                          grid_hw=(self.grid.rows, self.grid.cols), speed=self.speed[t], command=self.command[t],
                          prior=self.prior[t])

    def reward(self, batch: FrameBatch, keep: np.ndarray) -> np.ndarray:
        keep = np.asarray(keep, dtype=np.float64)
        out = np.zeros(len(batch.indices))
        for j, i in enumerate(batch.indices):
            num = den = 0.0
            for hz in self.hazards[int(i)]:
                w = 1.0 if hz.relevant else self.irrelevant_weight
                num += w * float(hz.coverage @ keep[j])
                den += w
            out[j] = num / den if den > 0 else 0.0
        return out


class _FrameRows:
    """Array-like ``rows[idx] -> np.stack([fn(i) for i in idx])`` so per-frame data is computed lazily."""

    def __init__(self, fn: Any) -> None:
        self.fn = fn

    def __getitem__(self, idx: Any) -> np.ndarray:
        if np.isscalar(idx):
            return self.fn(int(idx))
        return np.stack([self.fn(int(i)) for i in np.asarray(idx).reshape(-1)])


# ----------------------------------------------------------------------------- SimLingo (GPU)
class SimLingoDriftTask:
    """Reward from SimLingo's waypoints under the policy's merges (post-ViT emulation, m5_bridge)."""

    name = "simlingo_drift"

    def __init__(self, adapter: Any, records: Sequence[Any], encoder: torch.nn.Module, *, device: Any = "cuda",
                 w_path: float = 1.0, w_speed: float = 1.0, reward_mode: str = "teacher_forced",
                 prior_cfg: CommandPriorConfig = DEFAULT_PRIOR_CFG, cache_tokens: bool = True,
                 entropy_bins: int = 16) -> None:
        from drivesplit.policy.m5_bridge import PolicyMaskAdapter, block_grid

        if reward_mode not in ("teacher_forced", "generate"):
            raise ValueError(f"reward_mode must be teacher_forced|generate, got {reward_mode!r}")
        if getattr(adapter, "route_as", None) != "command":
            raise ValueError("M3 trains in SimLingo's command-navigation mode (route_as='command'), "
                             "the mode the command prior and CMD-swap audit refer to")
        self.base = adapter
        self.masked = PolicyMaskAdapter.from_adapter(adapter)
        self.records = list(records)
        self.encoder = encoder.eval()
        self.device = torch.device(device)
        self.w_path, self.w_speed = float(w_path), float(w_speed)
        self.reward_mode = reward_mode
        self.prior_cfg = prior_cfg
        self.grid = block_grid(self.masked.full_tokens, self.masked.n_tiles)
        self.base_num_tokens = self.masked.full_tokens
        self.cache_tokens = bool(cache_tokens)
        self._prep: Dict[int, Any] = {}
        self._dense: Dict[int, Any] = {}
        self._tokens: Dict[int, torch.Tensor] = {}
        self.entropy_bins = int(entropy_bins)
        self._entropy: Dict[int, np.ndarray] = {}
        self.entropy = _FrameRows(self.frame_entropy)
        self.feature_dim = int(getattr(encoder, "out_dim", 0)) or self._probe_dim()

    def _probe_dim(self) -> int:
        return int(self._frame_tokens(0).shape[-1])

    def __len__(self) -> int:
        return len(self.records)

    def prepared(self, i: int) -> Any:
        if i not in self._prep:
            self._prep[i] = self.masked.prepare(self.records[i])
        return self._prep[i]

    def dense(self, i: int) -> Any:
        """Dense (512-token) rollout of frame i, computed once."""
        if i not in self._dense:
            prep = self.prepared(i)
            self._dense[i] = self.masked.generate(prep, split_mask=np.zeros(self.masked.n_blocks, dtype=bool))
        return self._dense[i]

    def _frame_tokens(self, i: int) -> torch.Tensor:
        if i in self._tokens:
            return self._tokens[i]
        prep = self.prepared(i)
        canvas = tiles_to_canvas(prep.pixel_values[0, 0][None].to(self.device, dtype=torch.float32))
        with torch.no_grad():
            tok, hw = self.encoder(canvas)
        if hw != (self.grid.rows, self.grid.cols):
            raise ValueError(f"encoder grid {hw} != SimLingo merge-block grid {(self.grid.rows, self.grid.cols)}")
        tok = tok[0].float().cpu()
        if self.cache_tokens:
            self._tokens[i] = tok
        return tok

    def frame_entropy(self, i: int) -> np.ndarray:
        """M4's tile-major ``block_entropy`` of frame i's ViT tiles (APT baseline input, D5b), cached."""
        if i not in self._entropy:
            tiles = self.prepared(i).pixel_values[0, 0]
            self._entropy[i] = tile_major_entropy(tiles, self.entropy_bins, 2 * self.grid.rows)
        return self._entropy[i]

    def batch(self, indices: Sequence[int]) -> FrameBatch:
        idx = np.asarray(indices, dtype=np.int64)
        toks, speed, cmd, prior = [], [], [], []
        for i in idx:
            prep = self.prepared(int(i))
            toks.append(self._frame_tokens(int(i)))
            nav = prep.navigation
            c = 0 if nav is None else int(nav[0])
            v = float(prep.speed_rounded)
            speed.append(v)
            cmd.append(c)
            prior.append(build_command_prior(v, c, dist_to_command_from_target(prep.target_points[0]), grid=self.grid,
                                             cfg=self.prior_cfg))
        return FrameBatch(indices=idx, frame_ids=[self.records[int(i)].frame_id for i in idx],
                          region_tokens=torch.stack(toks), grid_hw=(self.grid.rows, self.grid.cols),
                          speed=torch.tensor(speed), command=torch.tensor(cmd, dtype=torch.long),
                          prior=torch.as_tensor(np.stack(prior)))

    def rollout(self, i: int, keep_row: np.ndarray) -> Any:
        prep = self.prepared(i)
        merged = canvas_to_tile_major(~np.asarray(keep_row, dtype=bool), self.grid)
        if self.reward_mode == "teacher_forced":
            return self.masked.teacher_force(prep, token_ids=self.dense(i).token_ids, split_mask=merged)
        return self.masked.generate(prep, split_mask=merged)

    def drift(self, i: int, keep_row: np.ndarray) -> Dict[str, float]:
        from drivesplit.policy.metrics import waypoint_drift

        return waypoint_drift(self.rollout(i, keep_row).action, self.dense(i).action)

    def reward(self, batch: FrameBatch, keep: np.ndarray) -> np.ndarray:
        out = np.zeros(len(batch.indices))
        for j, i in enumerate(batch.indices):
            d = self.drift(int(i), keep[j])
            out[j] = -(self.w_path * d["ade_path"] + self.w_speed * d["ade_speed"])
        return out
