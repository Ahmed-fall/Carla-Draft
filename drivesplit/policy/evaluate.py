"""Member 3: offline evaluation of the budget policy and the selection baselines.

For each target rho in the evaluation grid (``vision.rho_eval_grid``: 0.7, 0.5, 0.35) and each method:

* policy in ``expected`` mode (dynamic count) -> budget control error (plan target < 0.03); the
  ``threshold`` mode is reported next to it;
* policy in ``exact`` mode and the baselines (uniform, entropy / APT, random, prior) at the matched
  budget -> small-hazard fine recall, with frame-bootstrap CIs and paired differences
  (plan target: policy - max(uniform, APT) >= 8 points at rho = 0.5);
* on SimLingo tasks, waypoint ADE / FDE against dense SimLingo (plan metric), per method;
* ablations (DECISIONS D3b): ``no_distance`` re-runs the policy (exact) and the prior-only selector
  with the prior built without SimLingo's "in N meter" distance (junction at
  ``default_junction_m``), at ``ablation_rhos`` (0.5). Rows are named ``<method>_no_distance`` and
  paired against ``policy_exact``, so the difference is what the distance string is worth.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from drivesplit.policy import baselines as B
from drivesplit.policy.budget_policy import BudgetPolicy
from drivesplit.policy.command_prior import DEFAULT_PRIOR_CFG, build_command_prior
from drivesplit.policy.metrics import (
    budget_stats,
    check_budget_target,
    hazard_recall,
    paired_recall_diff_ci,
    recall_ci,
    summarise_drift,
)

ABLATIONS = ("no_distance",)


class DistanceDropped:
    """D3b ablation view of a task: same frames, prior rebuilt without the distance to the command.

    Junction commands then use ``default_junction_m`` (20 m), exactly the fallback the policy sees when
    SimLingo's prompt has no distance. Everything else (tokens, speed, command, rewards) is the task's.
    """

    def __init__(self, task: Any) -> None:
        self.task = task

    def __getattr__(self, name: str) -> Any:
        return getattr(self.task, name)

    def __len__(self) -> int:
        return len(self.task)

    def batch(self, indices: Sequence[int]) -> Any:
        b = self.task.batch(indices)
        cfg = getattr(self.task, "prior_cfg", DEFAULT_PRIOR_CFG)
        prior = np.stack([build_command_prior(float(v), int(c), None, grid=self.task.grid, cfg=cfg)
                          for v, c in zip(b.speed.tolist(), b.command.tolist(), strict=True)])
        return dataclasses.replace(b, prior=torch.as_tensor(prior, dtype=b.prior.dtype))


def ablation_task(task: Any, name: str) -> Any:
    if name == "no_distance":
        return DistanceDropped(task)
    raise ValueError(f"unknown ablation {name!r}; known: {ABLATIONS}")


@torch.no_grad()
def policy_decisions(policy: BudgetPolicy, task: Any, indices: Sequence[int], rho: float, mode: str, *,
                     batch_size: int = 128, device: Any = "cpu") -> Tuple[np.ndarray, np.ndarray]:
    """Keep masks ``[n, N]`` and realised rho ``[n]`` of the policy on ``indices``."""
    policy.eval()
    keeps, reals = [], []
    idx = np.asarray(indices, dtype=np.int64)
    for s in range(0, len(idx), batch_size):
        batch = task.batch(idx[s:s + batch_size])
        out = policy(batch.region_tokens.to(device), rho=float(rho), v_ego_mps=batch.speed.to(device),
                     command=batch.command.to(device), prior=batch.prior.to(device), grid_hw=batch.grid_hw)
        keep = policy.decide(out, float(rho), mode=mode).cpu()
        keeps.append(keep.numpy())
        reals.append(policy.realised_rho(keep).numpy())
    return np.concatenate(keeps), np.concatenate(reals).astype(np.float64)


def baseline_decisions(name: str, task: Any, indices: Sequence[int], rho: float, *, seed: int = 42) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.int64)
    batch = task.batch(idx)
    entropy = getattr(task, "entropy", None)
    return B.select_batch(name, rho, task.grid, task.base_num_tokens, frame_ids=batch.frame_ids, seed=seed,
                          entropy=None if entropy is None else entropy[idx], prior=batch.prior.numpy())


def evaluate_hazards(policy: Optional[BudgetPolicy], task: Any, indices: Sequence[int], hazards_per_frame: Sequence[Any],
                     *, rhos: Sequence[float] = (0.7, 0.5, 0.35), selectors: Sequence[str] = B.SELECTORS,
                     threshold: float = 0.5, n_resamples: int = 10_000, seed: int = 42, device: Any = "cpu",
                     relevant_only: bool = True, small_only: bool = True, ablations: Sequence[str] = (),
                     ablation_rhos: Sequence[float] = (0.5,)) -> Dict[str, Any]:
    """Budget control and small-hazard recall for the policy and the selection baselines.

    ``hazards_per_frame[i]`` lists the hazards of frame ``indices[i]``.
    """
    from drivesplit.policy.hazards import hazard_table

    idx = np.asarray(indices, dtype=np.int64)
    n = len(idx)
    table = hazard_table(hazards_per_frame, task.grid.n_regions, small_only=small_only, relevant_only=relevant_only)
    results: Dict[str, Any] = {"n_frames": n, "n_hazards": int(table["frame"].size), "threshold": threshold,
                               "per_rho": {}}
    budget_rows = []
    for rho in rhos:
        entry: Dict[str, Any] = {"methods": {}}
        keeps: Dict[str, np.ndarray] = {}
        if policy is not None:
            keep_d, real_d = policy_decisions(policy, task, idx, rho, "expected", device=device)
            st = budget_stats(real_d, rho)
            budget_rows.append(st)
            entry["budget_expected"] = st.to_dict()
            keeps["policy_expected"] = keep_d
            _, real_t = policy_decisions(policy, task, idx, rho, "threshold", device=device)
            entry["budget_threshold"] = budget_stats(real_t, rho).to_dict()
            keep_e, real_e = policy_decisions(policy, task, idx, rho, "exact", device=device)
            entry["budget_exact"] = budget_stats(real_e, rho).to_dict()
            keeps["policy_exact"] = keep_e
        for name in selectors:
            keeps[name] = baseline_decisions(name, task, idx, rho, seed=seed)
        extra = []
        if any(abs(rho - r) < 1e-9 for r in ablation_rhos):
            for ab in ablations:
                view = ablation_task(task, ab)
                if policy is not None:
                    keeps[f"policy_exact_{ab}"], _ = policy_decisions(policy, view, idx, rho, "exact", device=device)
                    extra.append(f"policy_exact_{ab}")
                if "prior" in selectors:
                    keeps[f"prior_{ab}"] = baseline_decisions("prior", view, idx, rho, seed=seed)
                    extra.append(f"prior_{ab}")
        for name, keep in keeps.items():
            entry["methods"][name] = {**hazard_recall(keep, table, threshold),
                                      "ci": recall_ci(keep, table, n, threshold=threshold, n_resamples=n_resamples,
                                                      seed=seed)}
        if policy is not None:
            entry["paired_vs_policy_exact"] = {
                name: paired_recall_diff_ci(keeps["policy_exact"], keeps[name], table, n, threshold=threshold,
                                            n_resamples=n_resamples, seed=seed)
                for name in (*selectors, *extra)}
        results["per_rho"][f"{rho:.2f}"] = entry
    if budget_rows:
        results["budget_target"] = check_budget_target(budget_rows)
    if policy is not None and "0.50" in results["per_rho"]:
        e = results["per_rho"]["0.50"]
        ref = [s for s in ("uniform", "entropy") if s in e["methods"]]
        if ref:
            best = max(ref, key=lambda s: e["methods"][s]["recall"])
            diff = e["paired_vs_policy_exact"][best]
            results["recall_target"] = {"rho": 0.5, "best_reference": best, "margin_points": 100.0 * diff["estimate"],
                                        "ci_points": [100.0 * diff["ci_low"], 100.0 * diff["ci_high"]],
                                        "required_points": 8.0, "passed": bool(100.0 * diff["estimate"] >= 8.0),
                                        "passed_ci_low": bool(100.0 * diff["ci_low"] >= 8.0)}
    return results


def evaluate_drift(policy: Optional[BudgetPolicy], task: Any, indices: Sequence[int], *,
                   rhos: Sequence[float] = (0.7, 0.5, 0.35), selectors: Sequence[str] = ("uniform", "entropy", "random"),
                   mode: str = "exact", n_resamples: int = 10_000, seed: int = 42, device: Any = "cpu",
                   ablations: Sequence[str] = (), ablation_rhos: Sequence[float] = (0.5,)) -> Dict[str, Any]:
    """Waypoint drift against dense SimLingo (``SimLingoDriftTask``) per method and rho."""
    idx = np.asarray(indices, dtype=np.int64)
    out: Dict[str, Any] = {"n_frames": len(idx), "mode": mode, "per_rho": {}}
    for rho in rhos:
        masks: Dict[str, np.ndarray] = {}
        if policy is not None:
            masks["policy_" + mode], _ = policy_decisions(policy, task, idx, rho, mode, device=device)
        for name in selectors:
            masks[name] = baseline_decisions(name, task, idx, rho, seed=seed)
        if policy is not None and any(abs(rho - r) < 1e-9 for r in ablation_rhos):
            for ab in ablations:
                masks[f"policy_{mode}_{ab}"], _ = policy_decisions(policy, ablation_task(task, ab), idx, rho, mode,
                                                                   device=device)
        entry: Dict[str, Any] = {}
        for name, keep in masks.items():
            rows: List[Dict[str, float]] = [task.drift(int(i), keep[j]) for j, i in enumerate(idx)]
            entry[name] = {**summarise_drift(rows, n_resamples=n_resamples, seed=seed),
                           "rho_real_mean": float(np.mean(((task.grid.n_regions + 3 * keep.sum(1))
                                                           / task.base_num_tokens)))}
        out["per_rho"][f"{rho:.2f}"] = entry
    return out
