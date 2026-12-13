"""Member 3: PPO + Lagrangian Dual Budget Controller Scaffold.

Implements the primal-dual budget constraint update:
    lambda_{t+1} = max(0, lambda_t + eta_lambda * (P_bar_t - rho))

While keeping InternViT-300M and Qwen2-0.5B frozen, Member 3 trains the dynamic
splitting policy across randomly sampled rho ~ Uniform(0.35, 0.85) targeting
budget control error |P_bar - rho| < 3%.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class PPOLagrangianConfig:
    rho_min: float = 0.35
    rho_max: float = 0.85
    ppo_clip_eps: float = 0.2
    lagrangian_init: float = 1.0
    lagrangian_eta: float = 0.05
    lambda_max: float = 50.0


class LagrangianBudgetController:
    """Dual variable manager enforcing target token budget `rho`."""

    def __init__(self, cfg: PPOLagrangianConfig | None = None) -> None:
        self.cfg = cfg or PPOLagrangianConfig()
        self.lam: float = float(self.cfg.lagrangian_init)

    def sample_training_rho(self, rng: random.Random | None = None) -> float:
        r = rng if rng is not None else random
        return r.uniform(self.cfg.rho_min, self.cfg.rho_max)

    def update_dual(self, effective_rho: float, target_rho: float) -> Tuple[float, float]:
        """Apply projected gradient ascent on dual multiplier `lambda`.

        Returns:
            `(new_lambda, signed_budget_error)` where `signed_budget_error = effective_rho - target_rho`.
        """
        err = float(effective_rho) - float(target_rho)
        self.lam = min(
            self.cfg.lambda_max,
            max(0.0, self.lam + self.cfg.lagrangian_eta * err),
        )
        return self.lam, err

    def compute_penalized_reward(
        self,
        task_reward: float,
        effective_rho: float,
        target_rho: float,
    ) -> float:
        """Compute Lagrangian-penalized reward R_total = R_task - lambda * (P_bar - rho)."""
        return float(task_reward) - self.lam * (float(effective_rho) - float(target_rho))

    def state_dict(self) -> Dict[str, float]:
        return {"lambda": self.lam}

    def load_state_dict(self, state: Dict[str, float]) -> None:
        self.lam = float(state["lambda"])
