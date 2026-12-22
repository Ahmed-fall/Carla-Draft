"""Member 3: PPO-Lagrangian training loop for the dynamic budget policy.

One update:

1. Draw ``rollout_frames`` frames and one ``rho ~ U[rho_min, rho_max]`` per frame (plan item 2:
   "sampling random rho in [0.35, 0.85] during training").
2. Sample keep masks from the current policy; realised ``rho_real = (N + 3 n_kept) / base``.
3. Reward ``R = R_task - lambda(rho) (rho_real - rho) - (c / 2) (rho_real - rho)^2``.
4. PPO epochs over minibatches (clipped surrogate per region, value loss, entropy bonus, KL stop).
5. Dual step per rho bin: ``lambda <- [lambda + eta (P_bar - rho)]_+`` (``BinnedLagrangian``).

Only the decision head (M2's modules plus M3's conditioning) and the critic are optimised; the region
encoder, the ViT and the LLM are frozen (plan item 3).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from drivesplit.policy.budget_policy import BudgetPolicy
from drivesplit.policy.ppo_lagrangian import BinnedLagrangian, PPOLagrangianConfig, ppo_policy_loss
from drivesplit.policy.rewards import BudgetTask, FrameBatch


def region_log_prob(logits: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Per-region Bernoulli log-probabilities ``[B, N]``."""
    return -F.binary_cross_entropy_with_logits(logits, keep.to(logits.dtype), reduction="none")


@dataclass
class Rollout:
    batch: FrameBatch
    rho: torch.Tensor  # [B]
    keep: torch.Tensor  # [B, N] bool
    old_logp: torch.Tensor  # [B, N]
    old_value: torch.Tensor  # [B]
    rho_real: np.ndarray
    task_reward: np.ndarray
    penalty: np.ndarray
    reward: torch.Tensor  # [B]
    seconds: float = 0.0  # wall time of collect()


@dataclass
class UpdateStats:
    update: int
    frames: int
    task_reward: float
    reward: float
    mean_abs_budget_err: float
    mean_signed_budget_err: float
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_frac: float
    epochs_run: int
    lambda_mean: float
    lambda_min: float
    lambda_max: float
    seconds: float  # wall time of the whole update: rollout (SimLingo rewards) + PPO step
    rollout_seconds: float = 0.0  # collect(): region tokens, policy sample, task rewards
    update_seconds: float = 0.0  # PPO epochs + dual update

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


class PPOLagrangianTrainer:
    def __init__(self, policy: BudgetPolicy, task: BudgetTask, cfg: PPOLagrangianConfig, *, device: Any = "cpu",
                 train_indices: Optional[Sequence[int]] = None) -> None:
        cfg.validate()
        self.policy = policy.to(device)
        self.task = task
        self.cfg = cfg
        self.device = torch.device(device)
        self.duals = BinnedLagrangian(cfg)
        self.train_indices = np.arange(len(task)) if train_indices is None else np.asarray(train_indices, dtype=np.int64)
        if self.train_indices.size == 0:
            raise ValueError("no training frames")
        if policy.encoder is not None:
            for p in policy.encoder.parameters():
                p.requires_grad_(False)
        actor = [p for p in policy.head.parameters() if p.requires_grad]
        critic = [p for p in policy.critic.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam([{"params": actor, "lr": cfg.lr_policy},
                                           {"params": critic, "lr": cfg.lr_critic}])
        self.rng = np.random.default_rng(int(cfg.seed))
        self.gen = torch.Generator(device="cpu").manual_seed(int(cfg.seed))
        self.updates_done = 0
        self.history: List[Dict[str, float]] = []

    # ------------------------------------------------------------------ rollouts
    def _forward(self, batch: FrameBatch, rho: torch.Tensor):
        return self.policy(batch.region_tokens.to(self.device), rho=rho.to(self.device),
                           v_ego_mps=batch.speed.to(self.device), command=batch.command.to(self.device),
                           prior=batch.prior.to(self.device), grid_hw=batch.grid_hw)

    @torch.no_grad()
    def collect(self) -> Rollout:
        t0 = time.perf_counter()
        roll = self._collect()
        roll.seconds = time.perf_counter() - t0
        return roll

    def _collect(self) -> Rollout:
        cfg = self.cfg
        n = min(cfg.rollout_frames, self.train_indices.size)
        idx = self.rng.choice(self.train_indices, size=n, replace=self.train_indices.size < cfg.rollout_frames)
        batch = self.task.batch(idx)
        rho = torch.as_tensor(self.rng.uniform(cfg.rho_min, cfg.rho_max, size=n), dtype=torch.float32)
        self.policy.eval()
        out = self._forward(batch, rho)
        probs = out.probs.cpu()
        keep = torch.rand(probs.shape, generator=self.gen) < probs
        old_logp = region_log_prob(out.logits.cpu(), keep)
        rho_real = self.policy.realised_rho(keep).numpy().astype(np.float64)
        task_r = np.asarray(self.task.reward(batch, keep.numpy()), dtype=np.float64)
        penalty = self.duals.penalty(rho_real, rho.numpy())
        reward = torch.as_tensor(task_r - penalty, dtype=torch.float32)
        return Rollout(batch=batch, rho=rho, keep=keep, old_logp=old_logp, old_value=out.value.cpu(),
                       rho_real=rho_real, task_reward=task_r, penalty=penalty, reward=reward)

    # ------------------------------------------------------------------ PPO update
    def update(self, roll: Rollout) -> UpdateStats:
        cfg = self.cfg
        t0 = time.perf_counter()
        adv = roll.reward - roll.old_value
        if cfg.normalize_advantages and adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(roll.batch.indices)
        mb = max(1, min(cfg.minibatch_size, n))
        self.policy.train()
        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}
        epochs_run = 0
        stop = False
        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(n, generator=self.gen)
            for s in range(0, n, mb):
                sel = perm[s:s + mb]
                sub = FrameBatch(indices=roll.batch.indices[sel.numpy()], frame_ids=[],
                                 region_tokens=roll.batch.region_tokens[sel], grid_hw=roll.batch.grid_hw,
                                 speed=roll.batch.speed[sel], command=roll.batch.command[sel], prior=roll.batch.prior[sel])
                out = self._forward(sub, roll.rho[sel])
                keep = roll.keep[sel].to(self.device)
                new_lp = region_log_prob(out.logits, keep)
                old_lp = roll.old_logp[sel].to(self.device)
                a = adv[sel].to(self.device)
                if cfg.ratio_mode == "joint":
                    new_lp, old_lp = new_lp.sum(-1), old_lp.sum(-1)
                pl, info = ppo_policy_loss(new_lp, old_lp, a, cfg.ppo_clip_eps)
                vl = F.mse_loss(out.value, roll.reward[sel].to(self.device))
                ent = BudgetPolicy.entropy(out.logits).mean() / out.logits.shape[-1]
                loss = pl + cfg.value_coef * vl - cfg.entropy_coef * ent
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for g in self.optimizer.param_groups for p in g["params"]],
                                               cfg.max_grad_norm)
                self.optimizer.step()
                for k, v in (("policy_loss", pl.item()), ("value_loss", vl.item()), ("entropy", ent.item()),
                             ("approx_kl", info["approx_kl"]), ("clip_frac", info["clip_frac"])):
                    stats[k].append(v)
                if cfg.target_kl is not None and info["approx_kl"] > 1.5 * cfg.target_kl:
                    stop = True
                    break
            epochs_run += 1
            if stop:
                break
        self.duals.update(roll.rho_real, roll.rho.numpy())
        self.updates_done += 1
        err = roll.rho_real - roll.rho.numpy()
        lam = self.duals.lam
        dt = time.perf_counter() - t0
        out = UpdateStats(update=self.updates_done, frames=n, task_reward=float(roll.task_reward.mean()),
                          reward=float(roll.reward.mean()), mean_abs_budget_err=float(np.abs(err).mean()),
                          mean_signed_budget_err=float(err.mean()),
                          **{k: float(np.mean(v)) if v else float("nan") for k, v in stats.items()},
                          epochs_run=epochs_run, lambda_mean=float(lam.mean()), lambda_min=float(lam.min()),
                          lambda_max=float(lam.max()), seconds=roll.seconds + dt,
                          rollout_seconds=roll.seconds, update_seconds=dt)
        self.history.append(out.to_dict())
        return out

    def train(self, n_updates: Optional[int] = None, *, callback: Optional[Callable[[UpdateStats], None]] = None
              ) -> List[Dict[str, float]]:
        for _ in range(int(self.cfg.total_updates if n_updates is None else n_updates)):
            stats = self.update(self.collect())
            if callback is not None:
                callback(stats)
        return self.history

    # ------------------------------------------------------------------ state
    def state_dict(self) -> Dict[str, Any]:
        return {"policy": self.policy.state_dict(), "optimizer": self.optimizer.state_dict(),
                "duals": self.duals.state_dict(), "updates_done": self.updates_done, "cfg": self.cfg.to_dict(),
                "history": self.history, "rng": self.rng.bit_generator.state, "gen": self.gen.get_state()}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.policy.load_state_dict(state["policy"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.duals.load_state_dict(state["duals"])
        self.updates_done = int(state["updates_done"])
        self.history = list(state.get("history", []))
        if "rng" in state:
            self.rng.bit_generator.state = state["rng"]
        if "gen" in state:
            self.gen.set_state(state["gen"])
