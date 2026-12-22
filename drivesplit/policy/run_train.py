"""Member 3 CLI: train the dynamic budget policy with PPO + Lagrangian.

    # CPU check of the mechanics on synthetic scenes (no SimLingo, no GPU)
    python -m drivesplit.policy.run_train --task synthetic --run-id m3_synth_check

    # workstation: SimLingo waypoint-drift reward on extracted frames (command navigation mode)
    python -m drivesplit.policy.run_train --task simlingo --run-id m3_ppo_s42 policy.total_updates=300

Outputs in ``<results_dir>/<run_id>/``: ``policy.pt`` (latest), ``policy_uXXXX.pt`` (every
``ckpt_every`` updates), ``trainer_state.pt`` (resume), ``history.jsonl``, ``split.json``, ``meta.json``.
Rerunning with the same ``--run-id`` resumes from ``trainer_state.pt``. One row per run goes to M6's
``results/experiment_log.csv`` (Integration Rule 3) unless ``--no-log``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from drivesplit.config import load_config
from drivesplit.policy.checkpoint import build_policy, policy_arch_from_cfg, prior_cfg_from_cfg, save_checkpoint
from drivesplit.policy.ppo_lagrangian import PPOLagrangianConfig
from drivesplit.policy.trainer import PPOLagrangianTrainer
from drivesplit.utils.seeding import seed_everything

REPO_ROOT = Path(__file__).resolve().parents[2]


def route_key(frame_id: str) -> str:
    """``Scenario/Route/NNNN`` -> ``Scenario/Route`` (frames of one route are never split)."""
    parts = str(frame_id).split("/")
    return "/".join(parts[:-1]) if len(parts) > 1 else str(frame_id)


def split_by_route(frame_ids: Sequence[str], eval_fraction: float, seed: int) -> Tuple[List[int], List[int]]:
    """Deterministic route-level split: a route goes to eval when its hash falls below the fraction."""
    if not 0.0 <= eval_fraction < 1.0:
        raise ValueError(f"eval_fraction must be in [0, 1), got {eval_fraction}")
    train, ev = [], []
    for i, fid in enumerate(frame_ids):
        h = zlib.crc32(f"{seed}:{route_key(fid)}".encode("utf-8")) / 2 ** 32
        (ev if h < eval_fraction else train).append(i)
    if not train:
        raise ValueError("the split left no training frames")
    return train, ev


def _default_simlingo_adapter(cfg: Dict[str, Any]) -> Any:
    from drivesplit.causal.adapters.simlingo_adapter import load_simlingo
    from drivesplit.causal.determinism import resolve_dtype

    p0 = cfg["causal"]["phase0"]
    return load_simlingo(p0["checkpoint"], device=p0["device"], dtype=resolve_dtype(p0["dtype"]),
                         hydra_config=p0.get("hydra_config"), pretrained_dir=p0.get("pretrained_dir"),
                         max_new_tokens=int(p0["max_new_tokens"]), route_as="command")


def _default_records(cfg: Dict[str, Any]) -> List[Any]:
    from drivesplit.causal.data import Phase0FrameSource

    d = cfg["policy"]["data"]
    return list(Phase0FrameSource(d["sample_csv"], d["data_root"], limit=int(d["num_frames"])))


def build_task(cfg: Dict[str, Any], task_name: str, *, device: str, synthetic_frames: Optional[int] = None,
               adapter_factory: Callable[[Dict[str, Any]], Any] = _default_simlingo_adapter,
               records_factory: Callable[[Dict[str, Any]], List[Any]] = _default_records) -> Tuple[Any, Dict[str, Any]]:
    pol = cfg["policy"]
    arch = policy_arch_from_cfg(cfg)
    prior_cfg = prior_cfg_from_cfg(cfg)
    if task_name == "synthetic":
        from drivesplit.policy.rewards import SyntheticHazardTask

        syn = pol.get("synthetic", {})
        n = int(synthetic_frames or syn.get("num_frames", 1500))
        task = SyntheticHazardTask(n, seed=int(syn.get("scene_seed", 7)), base_num_tokens=arch["base_num_tokens"],
                                   prior_cfg=prior_cfg, irrelevant_weight=float(syn.get("irrelevant_weight", 0.2)),
                                   entropy_bins=arch["entropy_bins"])
        arch = {**arch, "encoder": "pixel_stats"}
        return task, arch
    if task_name == "simlingo":
        from drivesplit.policy.checkpoint import build_region_encoder
        from drivesplit.policy.rewards import SimLingoDriftTask

        adapter = adapter_factory(cfg)
        encoder = build_region_encoder(arch["encoder"], simlingo_model=adapter.model, region_px=arch["region_px"],
                                       bins=arch["entropy_bins"]).to(device)
        rw = pol.get("reward", {})
        task = SimLingoDriftTask(adapter, records_factory(cfg), encoder, device=device,
                                 w_path=float(rw.get("w_path", 1.0)), w_speed=float(rw.get("w_speed", 1.0)),
                                 reward_mode=str(rw.get("mode", "teacher_forced")), prior_cfg=prior_cfg,
                                 entropy_bins=arch["entropy_bins"])
        return task, arch
    raise ValueError(f"unknown task {task_name!r} (synthetic | simlingo)")


def config_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]


def main(argv: Optional[Sequence[str]] = None, *,
         adapter_factory: Callable[[Dict[str, Any]], Any] = _default_simlingo_adapter,
         records_factory: Callable[[Dict[str, Any]], List[Any]] = _default_records) -> int:
    ap = argparse.ArgumentParser(description="M3: train the dynamic budget policy (PPO + Lagrangian)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--task", choices=("synthetic", "simlingo"), default="synthetic")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--results-dir", default=None, help="default: <repo>/results")
    ap.add_argument("--device", default=None, help="default: causal.phase0.device for simlingo, cpu for synthetic")
    ap.add_argument("--updates", type=int, default=None, help="override policy.total_updates")
    ap.add_argument("--synthetic-frames", type=int, default=None)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--no-log", action="store_true", help="do not append to results/experiment_log.csv")
    ap.add_argument("--log-csv", default=None)
    ap.add_argument("overrides", nargs="*", help="dot-notation overrides, e.g. policy.lagrangian_eta=1.0")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, overrides=args.overrides)
    pol = cfg["policy"]
    train_cfg = PPOLagrangianConfig.from_cfg(pol, cfg.get("vision"))
    device = args.device or (cfg["causal"]["phase0"].get("device", "cuda") if args.task == "simlingo" else "cpu")
    seed_everything(train_cfg.seed)
    run_id = args.run_id or f"m3_ppo_{args.task}_s{train_cfg.seed}"
    out_dir = Path(args.results_dir or REPO_ROOT / "results") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    task, arch = build_task(cfg, args.task, device=device, synthetic_frames=args.synthetic_frames,
                            adapter_factory=adapter_factory, records_factory=records_factory)
    frame_ids = task.frame_ids if hasattr(task, "frame_ids") else [r.frame_id for r in task.records]
    data_cfg = pol.get("data", {})
    train_idx, eval_idx = split_by_route(frame_ids, float(data_cfg.get("eval_fraction", 0.2)),
                                         int(data_cfg.get("split_seed", 42)))
    split_path = out_dir / "split.json"
    split = {"train": train_idx, "eval": eval_idx, "frame_ids": list(frame_ids)}
    if split_path.exists() and json.loads(split_path.read_text())["frame_ids"] != list(frame_ids):
        raise ValueError(f"{split_path} was written for other frames; use a new --run-id")
    split_path.write_text(json.dumps(split))

    encoder = getattr(task, "encoder", None)
    policy = build_policy(arch, in_dim=task.feature_dim, encoder=encoder)
    trainer = PPOLagrangianTrainer(policy, task, train_cfg, device=device, train_indices=train_idx)
    state_path = out_dir / "trainer_state.pt"
    if state_path.exists():
        trainer.load_state_dict(torch.load(state_path, map_location=device))
        print(f"resumed {run_id} at update {trainer.updates_done}")
    meta = {"run_id": run_id, "task": args.task, "arch": arch, "train_cfg": train_cfg.to_dict(),
            "prior_cfg": prior_cfg_from_cfg(cfg).to_dict(), "n_train": len(train_idx), "n_eval": len(eval_idx),
            "config_hash": config_hash({"arch": arch, "train": train_cfg.to_dict()}), "policy": policy.describe()}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    total = int(args.updates if args.updates is not None else train_cfg.total_updates)
    hist_path = out_dir / "history.jsonl"

    def save(tag: Optional[str] = None) -> None:
        torch.save(trainer.state_dict(), state_path)
        ck = save_checkpoint(out_dir / "policy.pt", policy, arch, duals=trainer.duals.state_dict(),
                             prior_cfg=prior_cfg_from_cfg(cfg), train_cfg=train_cfg.to_dict(),
                             extra={"run_id": run_id, "task": args.task, "updates": trainer.updates_done})
        if tag:
            (out_dir / f"policy_{tag}.pt").write_bytes(ck.read_bytes())

    while trainer.updates_done < total:
        st = trainer.update(trainer.collect())
        with hist_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(st.to_dict()) + "\n")
        if st.update % 10 == 0 or st.update == total or st.update <= 2:
            print(f"[{run_id}] u{st.update:4d} task_r={st.task_reward:.4f} |rho_err|={st.mean_abs_budget_err:.4f} "
                  f"signed={st.mean_signed_budget_err:+.4f} lam={st.lambda_mean:.3f} kl={st.approx_kl:.4f} "
                  f"ep={st.epochs_run} {st.seconds:.1f}s (rollout {st.rollout_seconds:.1f}s, "
                  f"{st.rollout_seconds / max(st.frames, 1):.2f}s/frame)", flush=True)
        if args.ckpt_every and st.update % args.ckpt_every == 0:
            save(f"u{st.update:04d}")
    save()

    if not args.no_log:
        from drivesplit.causal.winlock import install as _fcntl_on_windows

        _fcntl_on_windows()  # M6's logger imports the Unix-only fcntl (M5 fix, reused)
        from drivesplit.utils.experiment_logger import log_experiment_run

        last = trainer.history[-1] if trainer.history else {}
        log_experiment_run(run_id=run_id, member="M3", phase=str(cfg["experiment"].get("phase", "phase1")),
                           method="drivesplit_policy_train", seed=train_cfg.seed, rho=0.5 * (train_cfg.rho_min + train_cfg.rho_max),
                           eval_mode="offline", split=args.task, budget_error=last.get("mean_abs_budget_err"),
                           notes=f"PPO-Lagrangian train; updates={trainer.updates_done}; task_reward={last.get('task_reward')}; "
                                 f"config_hash={meta['config_hash']}" + ("; SYNTHETIC (not a driving result)"
                                                                         if args.task == "synthetic" else ""),
                           csv_path=args.log_csv)
    print(f"done: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
