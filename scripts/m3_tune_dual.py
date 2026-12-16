#!/usr/bin/env python3
"""M3 plan item 4: tune the dual step eta_lambda and the PPO clip ratio (and the dual form).

Runs a small grid of PPO-Lagrangian settings on one task and reports, per setting, the budget control
error per target rho on held-out frames (threshold mode) and the small-hazard recall at rho = 0.5.
The task is built once and shared by all settings. On the CPU it uses the synthetic scenes, which check
the *mechanics* of budget control; the chosen values are re-checked on SimLingo on the workstation.

    python scripts/m3_tune_dual.py --out docs/m3/verification/dual_tuning.json --updates 120
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from drivesplit.config import load_config
from drivesplit.policy.checkpoint import build_policy
from drivesplit.policy.evaluate import evaluate_hazards
from drivesplit.policy.ppo_lagrangian import PPOLagrangianConfig
from drivesplit.policy.run_train import build_task, split_by_route
from drivesplit.policy.trainer import PPOLagrangianTrainer
from drivesplit.utils.seeding import seed_everything

GRID = [  # (name, dual_mode, eta, augmented_coef, clip)
    ("plan_literal", "inequality", 0.05, 0.0, 0.2),
    ("ineq_eta1", "inequality", 1.0, 0.0, 0.2),
    ("eq_eta0.05", "equality", 0.05, 0.0, 0.2),
    ("eq_eta0.5", "equality", 0.5, 0.0, 0.2),
    ("eq_eta1", "equality", 1.0, 0.0, 0.2),
    ("eq_eta2", "equality", 2.0, 0.0, 0.2),
    ("eq_eta1_c5", "equality", 1.0, 5.0, 0.2),
    ("eq_eta1_clip0.1", "equality", 1.0, 0.0, 0.1),
    ("eq_eta1_clip0.3", "equality", 1.0, 0.0, 0.3),
    # second round, after the first showed pure-integral duals oscillate (augmented term = proportional part)
    ("eq_eta0.05_c5", "equality", 0.05, 5.0, 0.2),
    ("ineq_eta1_c5", "inequality", 1.0, 5.0, 0.2),
    ("eq_eta1_c2", "equality", 1.0, 2.0, 0.2),
    ("eq_eta1_c10", "equality", 1.0, 10.0, 0.2),
    ("eq_eta0.5_c5", "equality", 0.5, 5.0, 0.2),
    ("eq_eta1_c5_clip0.1", "equality", 1.0, 5.0, 0.1),
    ("eq_eta1_c5_clip0.3", "equality", 1.0, 5.0, 0.3),
    ("ineq_eta1_c10", "inequality", 1.0, 10.0, 0.2),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=120)
    ap.add_argument("--frames", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", default=None, help="comma-separated setting names")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(overrides=args.overrides)
    t0 = time.perf_counter()
    task, arch = build_task(cfg, "synthetic", device="cpu", synthetic_frames=args.frames)
    print(f"task: {len(task)} frames in {time.perf_counter() - t0:.0f}s", flush=True)
    train_idx, eval_idx = split_by_route(task.frame_ids, float(cfg["policy"]["data"]["eval_fraction"]),
                                         int(cfg["policy"]["data"]["split_seed"]))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    names = None if args.only is None else set(args.only.split(","))
    for name, mode, eta, c, clip in GRID:
        if names is not None and name not in names:
            continue
        if name in results:
            print(f"skip {name} (done)")
            continue
        seed_everything(args.seed)
        pcfg = PPOLagrangianConfig.from_cfg({**cfg["policy"], "dual_mode": mode, "lagrangian_eta": eta,
                                             "augmented_coef": c, "ppo_clip_eps": clip, "seed": args.seed,
                                             "rollout_frames": 128, "minibatch_size": 32}, cfg.get("vision"))
        policy = build_policy({**arch, "head_dim": 64}, in_dim=task.feature_dim, encoder=task.encoder)
        tr = PPOLagrangianTrainer(policy, task, pcfg, train_indices=train_idx)
        t1 = time.perf_counter()
        tr.train(args.updates)
        res = evaluate_hazards(policy, task, eval_idx, [task.hazards[i] for i in eval_idx],
                               rhos=(0.7, 0.5, 0.35), n_resamples=args.bootstrap, seed=args.seed)
        tail = tr.history[-10:]
        results[name] = {
            "dual_mode": mode, "eta": eta, "augmented_coef": c, "clip": clip, "updates": args.updates,
            "train_seconds": time.perf_counter() - t1,
            "train_tail_abs_budget_err": float(np.mean([h["mean_abs_budget_err"] for h in tail])),
            "train_tail_signed_budget_err": float(np.mean([h["mean_signed_budget_err"] for h in tail])),
            "train_tail_task_reward": float(np.mean([h["task_reward"] for h in tail])),
            "budget_error": {k: v["budget_expected"]["budget_error"] for k, v in res["per_rho"].items()},
            "budget_error_threshold_mode": {k: v["budget_threshold"]["budget_error"] for k, v in res["per_rho"].items()},
            "budget_target_passed": res["budget_target"]["passed"],
            "recall_rho0.5": {k: v["recall"] for k, v in res["per_rho"]["0.50"]["methods"].items()},
            "recall_target": res.get("recall_target"),
            "history": tr.history,
        }
        out_path.write_text(json.dumps(results, indent=1))
        r = results[name]
        print(f"{name:18s} budget_err={ {k: round(v, 4) for k, v in r['budget_error'].items()} } "
              f"pass={r['budget_target_passed']} recall0.5 policy={r['recall_rho0.5']['policy_exact']:.3f} "
              f"uniform={r['recall_rho0.5']['uniform']:.3f} entropy={r['recall_rho0.5']['entropy']:.3f} "
              f"({r['train_seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
