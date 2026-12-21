"""Member 3 CLI: offline evaluation of a trained budget policy against the selection baselines.

    python -m drivesplit.policy.run_eval --task synthetic --run-id m3_synth_check
    python -m drivesplit.policy.run_eval --task simlingo --run-id m3_ppo_s42 --drift

Reads ``<results_dir>/<run_id>/policy.pt`` and ``split.json`` (evaluation frames = the held-out
routes) and writes ``eval.json`` and ``eval_summary.md`` next to them:

* budget control error per target rho (threshold mode) and the plan check (< 0.03);
* small-hazard fine recall per method with frame-bootstrap CIs, and the paired margin of the policy
  over the best of uniform / APT at rho = 0.5 (plan check: >= 8 points);
* with ``--drift`` (SimLingo only): waypoint ADE / FDE against dense SimLingo per method and rho.

On SimLingo, hazards come from ``boxes/*.json.gz`` next to each frame's ``rgb/`` folder
(extract them with ``scripts/m3_extract_boxes.py``). One log row per rho goes to M6's
``experiment_log.csv`` unless ``--no-log``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from drivesplit.config import load_config
from drivesplit.policy.checkpoint import load_checkpoint
from drivesplit.policy.evaluate import evaluate_drift, evaluate_hazards
from drivesplit.policy.run_train import REPO_ROOT, _default_records, _default_simlingo_adapter, build_task


def _fmt(x: Any, nd: int = 3) -> str:
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "n/a"


def _est_ci(v: Optional[Dict[str, Any]]) -> str:
    return "n/a" if not v else f"{_fmt(v['estimate'])} [{_fmt(v['ci_low'])}, {_fmt(v['ci_high'])}]"


def summary_markdown(res: Dict[str, Any], *, synthetic: bool) -> str:
    lines = ["# M3 evaluation summary", ""]
    if synthetic:
        lines += ["**Synthetic scenes: this checks M3's mechanics, it is not a driving result.**", ""]
    lines.append(f"Frames: {res['n_frames']}; small hazards scored: {res['n_hazards']}; "
                 f"recall threshold: {res['threshold']}")
    lines += ["", "## Budget control (expected-count mode; threshold mode for reference)", "",
              "| target rho | mean realised | budget error | mean frame error | threshold-mode error |",
              "|---|---|---|---|---|"]
    for rho, e in res["per_rho"].items():
        b = e.get("budget_expected")
        t = e.get("budget_threshold") or {}
        if b:
            lines.append(f"| {rho} | {_fmt(b['mean_realised'])} | {_fmt(b['budget_error'], 4)} | "
                         f"{_fmt(b['mean_abs_frame_error'], 4)} | {_fmt(t.get('budget_error'), 4)} |")
    if "budget_target" in res:
        bt = res["budget_target"]
        lines += ["", f"Plan target budget error < {bt['max_error']}: **{'PASS' if bt['passed'] else 'FAIL'}** "
                      f"(worst {_fmt(bt['worst_error'], 4)} at rho {bt['worst_rho']})"]
    lines += ["", "## Small-hazard fine recall (matched budget)", "", "| rho | method | recall | 95% CI | mean fine share |",
              "|---|---|---|---|---|"]
    for rho, e in res["per_rho"].items():
        for name, m in e["methods"].items():
            ci = m["ci"]
            lines.append(f"| {rho} | {name} | {_fmt(m['recall'])} | [{_fmt(ci['ci_low'])}, {_fmt(ci['ci_high'])}] | "
                         f"{_fmt(m['mean_fine_share'])} |")
    if "recall_target" in res:
        rt = res["recall_target"]
        lines += ["", f"Plan target at rho 0.5: policy (exact) minus best of uniform / APT ({rt['best_reference']}) "
                      f"= {_fmt(rt['margin_points'], 1)} points, 95% CI [{_fmt(rt['ci_points'][0], 1)}, "
                      f"{_fmt(rt['ci_points'][1], 1)}]; required >= 8: **{'PASS' if rt['passed'] else 'FAIL'}** "
                      f"(CI lower bound >= 8: {'yes' if rt['passed_ci_low'] else 'no'})"]
    if "drift" in res:
        lines += ["", "## Waypoint drift vs dense SimLingo", "", "| rho | method | ADE path | FDE path | ADE speed | FDE speed |",
                  "|---|---|---|---|---|---|"]
        for rho, e in res["drift"]["per_rho"].items():
            for name, d in e.items():
                cells = [_est_ci(d.get(k)) for k in ("ade_path", "fde_path", "ade_speed", "fde_speed")]
                lines.append(f"| {rho} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _simlingo_hazards(task: Any, indices: Sequence[int], cfg: Dict[str, Any]) -> Optional[List[List[Any]]]:
    from drivesplit.policy.hazards import HazardConfig, boxes_path_for_rgb, frame_hazards, load_boxes

    hcfg = HazardConfig.from_cfg(cfg["policy"].get("hazards"))
    out, missing = [], 0
    for i in indices:
        path = boxes_path_for_rgb(task.records[int(i)].rgb_path)
        if not path.is_file():
            missing += 1
            out.append([])
            continue
        out.append(frame_hazards(load_boxes(path), cfg=hcfg, grid=task.grid))
    if missing == len(indices):
        print("no boxes/*.json.gz found next to the frames; run scripts/m3_extract_boxes.py first. "
              "Skipping hazard recall.", file=sys.stderr)
        return None
    if missing:
        print(f"warning: {missing} of {len(indices)} frames have no box file; they count as frames without hazards",
              file=sys.stderr)
    return out


def main(argv: Optional[Sequence[str]] = None, *, adapter_factory=_default_simlingo_adapter,
         records_factory=_default_records) -> int:
    ap = argparse.ArgumentParser(description="M3: evaluate a trained budget policy")
    ap.add_argument("--config", default=None)
    ap.add_argument("--task", choices=("synthetic", "simlingo"), default="synthetic")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--checkpoint", default=None, help="default: <results>/<run_id>/policy.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--synthetic-frames", type=int, default=None)
    ap.add_argument("--drift", action="store_true", help="also measure waypoint drift (SimLingo only)")
    ap.add_argument("--all-frames", action="store_true", help="evaluate every frame, not only the held-out routes")
    ap.add_argument("--no-ablations", action="store_true",
                    help="skip the D3b ablation rows (policy.eval.ablations, default: no_distance at rho 0.5)")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--log-csv", default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, overrides=args.overrides)
    pol = cfg["policy"]
    ev = pol.get("eval", {})
    device = args.device or (cfg["causal"]["phase0"].get("device", "cuda") if args.task == "simlingo" else "cpu")
    run_dir = Path(args.results_dir or REPO_ROOT / "results") / args.run_id
    task, _ = build_task(cfg, args.task, device=device, synthetic_frames=args.synthetic_frames,
                         adapter_factory=adapter_factory, records_factory=records_factory)
    encoder = getattr(task, "encoder", None)
    policy, payload = load_checkpoint(args.checkpoint or run_dir / "policy.pt", encoder=encoder, map_location=device)
    policy.to(device)

    split_path = run_dir / "split.json"
    if args.all_frames or not split_path.exists():
        indices = list(range(len(task)))
    else:
        split = json.loads(split_path.read_text())
        frame_ids = task.frame_ids if hasattr(task, "frame_ids") else [r.frame_id for r in task.records]
        if split["frame_ids"] != list(frame_ids):
            raise ValueError(f"{split_path} lists other frames than this task; pass --all-frames or the right config")
        indices = split["eval"] or list(range(len(task)))

    rhos = [float(r) for r in ev.get("rhos", cfg["vision"].get("rho_eval_grid", [0.7, 0.5, 0.35]))]
    n_res = int(ev.get("bootstrap_resamples", 10_000))
    seed = int(pol.get("seed", 42))
    ablations = [] if args.no_ablations else [str(a) for a in ev.get("ablations", ["no_distance"])]
    ablation_rhos = [float(r) for r in ev.get("ablation_rhos", [0.5])]
    if args.task == "synthetic":
        hazards = [task.hazards[i] for i in indices]
    else:
        hazards = _simlingo_hazards(task, indices, cfg)
    res: Dict[str, Any] = {"run_id": args.run_id, "task": args.task, "checkpoint": payload.get("extra", {}),
                           "git_commit_ckpt": payload.get("git_commit")}
    if hazards is not None:
        res.update(evaluate_hazards(policy, task, indices, hazards, rhos=rhos, threshold=float(ev.get("recall_threshold", 0.5)),
                                    n_resamples=n_res, seed=seed, device=device, ablations=ablations,
                                    ablation_rhos=ablation_rhos))
    else:
        res.update({"n_frames": len(indices), "n_hazards": 0, "threshold": None, "per_rho": {}})
    if args.drift:
        if args.task != "simlingo":
            raise ValueError("--drift needs --task simlingo")
        res["drift"] = evaluate_drift(policy, task, indices, rhos=rhos, n_resamples=n_res, seed=seed, device=device,
                                      ablations=ablations, ablation_rhos=ablation_rhos)

    (run_dir / "eval.json").write_text(json.dumps(res, indent=2, default=float))
    md = summary_markdown(res, synthetic=args.task == "synthetic") if res["per_rho"] or "drift" in res else "no results\n"
    (run_dir / "eval_summary.md").write_text(md)
    print(md)

    if not args.no_log:
        from drivesplit.causal.winlock import install as _fcntl_on_windows

        _fcntl_on_windows()
        from drivesplit.utils.experiment_logger import log_experiment_run

        for rho in rhos:
            key = f"{rho:.2f}"
            b = res["per_rho"].get(key, {}).get("budget_expected", {})
            d = res.get("drift", {}).get("per_rho", {}).get(key, {}).get("policy_exact", {})
            rec = res["per_rho"].get(key, {}).get("methods", {}).get("policy_exact", {})
            log_experiment_run(
                run_id=f"{args.run_id}_eval_rho{key}", member="M3", phase=str(cfg["experiment"].get("phase", "phase1")),
                method="drivesplit_policy", seed=seed, rho=rho, eval_mode="offline", split=args.task,
                ade=(d.get("ade_path") or {}).get("estimate"), fde=(d.get("fde_path") or {}).get("estimate"),
                budget_error=b.get("budget_error"),
                notes=f"small-hazard recall={rec.get('recall')}; n_frames={res['n_frames']}"
                      + ("; SYNTHETIC (not a driving result)" if args.task == "synthetic" else ""),
                csv_path=args.log_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
