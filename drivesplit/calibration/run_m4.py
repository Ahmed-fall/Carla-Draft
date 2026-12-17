"""Run the matched-budget M4 offline command audit on a pinned junction sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from drivesplit.calibration.adapters import (
    M4_METHODS,
    SPLIT_METHODS,
    build_m4_adapter,
    load_split_backend,
)
from drivesplit.calibration.audit_metrics import (
    BASELINES,
    adherence_by_bin,
    choose_baseline,
    commitment_gap_by_speed,
    csi,
    csi_ci,
    d50,
)
from drivesplit.calibration.command_audit import AUDIT_ROW_FIELDS, JUNCTION_SWAPS, audit_frame
from drivesplit.causal.checkpoint import RunParts, checkpoint_identity
from drivesplit.causal.data import Phase0FrameSource
from drivesplit.causal.determinism import deterministic_mode, resolve_dtype
from drivesplit.causal.grid import Cell, _as_list
from drivesplit.causal.metrics import ade_fde
from drivesplit.causal.run_audit import _default_adapter
from drivesplit.causal.run_grid import _check_grid_meta
from drivesplit.causal.run_phase1 import _json_safe
from drivesplit.causal.types import Action
from drivesplit.causal.winlock import install as install_winlock
from drivesplit.config import load_config
from drivesplit.utils.experiment_logger import log_experiment_run, read_experiment_log
from drivesplit.utils.git_info import get_git_commit, is_git_dirty


def m4_cells(p, default_seed):
    methods = list(dict.fromkeys(["vanilla", *_as_list(p["methods"])]))
    seeds = list(dict.fromkeys(map(int, _as_list(p["seeds"]))))
    stochastic = _as_list(p["stochastic_methods"])
    allowed = ("vanilla", "random_split", *M4_METHODS)
    if not seeds and set(methods).intersection(stochastic):
        raise ValueError("Stochastic methods require at least one seed")
    cells = [Cell("vanilla", 1.0, default_seed)]
    for method in methods[1:]:
        if method not in allowed:
            raise ValueError(f"Unknown M4 method {method!r}")
        ratios = (p.get("method_rhos") or {}).get(method, p["rhos"])
        for rho in dict.fromkeys(map(float, _as_list(ratios))):
            if not 0.25 <= rho <= 1:
                raise ValueError(f"Compression ratio must be in [0.25, 1], got {rho}")
            cells.extend(Cell(method, rho, seed) for seed in (seeds if method in stochastic else [default_seed]))
    return cells


def final_grid_options(cfg, baseline_run):
    final = cfg["calibration"]["final"]
    methods = _as_list(final["methods"])
    best = final.get("best_baseline")
    if "best_baseline" in methods and not best:
        if baseline_run is None:
            raise ValueError("The final grid needs --baseline-run or calibration.final.best_baseline")
        cells = json.loads((baseline_run / "summary.json").read_text(encoding="utf-8"))["cells"]
        best = choose_baseline(cells)
    if best:
        if best not in BASELINES:
            raise ValueError(f"Unknown baseline {best!r}")
        cfg["calibration"]["final"]["best_baseline"] = best
    audit = cfg["calibration"]["audit"]
    return {**audit, "methods": [best if m == "best_baseline" else m for m in methods],
            "rhos": final["rhos"], "method_rhos": final.get("method_rhos", {}),
            "stochastic_methods": [*_as_list(audit["stochastic_methods"]), *SPLIT_METHODS]}


def check_dense_split(base, name, backend, record, cfg, seed):
    """Gate compressed SPLIT comparisons on the trained backend's dense reference."""
    with deterministic_mode(seed):
        reference = base.generate(base.prepare(record))
        comparison = build_m4_adapter(name, base, 1.0, cfg, seed=seed, split_backend=backend)
        candidate = comparison.generate(comparison.prepare(record))
    threshold = cfg["causal"]["injection_ade_threshold_m"]
    for head in ("q_p", "q_w"):
        ade, _ = ade_fde(getattr(candidate.action, head), getattr(reference.action, head))
        if not ade < threshold:
            raise ValueError(f"{name} dense reference {head} ADE {ade:.6g} m exceeds the {threshold:g} m gate")


def _source(p):
    return Phase0FrameSource(p["frames_csv"], p["data_root"], limit=p.get("num_frames"), require_commentary=False)


def _atomic_json(path, payload):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _summarize(df, cell, p):
    valid = df[df["commentary_mode"].notna()]
    true = valid[valid["commentary_mode"].eq("regen") & valid["run_command"].eq(valid["command"])]
    metrics = ("ade_p", "fde_p", "ade_w", "fde_w", "attn_cmd", "attn_img", "rho_llm_realized",
               "llm_tflops", "kv_cache_mb")
    summary = {k: float(true[k].astype(float).median()) if k in true else None for k in metrics}
    rates = adherence_by_bin(valid, p["junction_bins_m"])
    first_three = rates[rates["bin_centre"].lt(15)]
    count = int(first_three["n"].sum())
    summary.update(method=cell.model, rho_target=cell.rho, seed=cell.seed, cell_id=cell.cell_id,
                   n_frames=len(true), n_skipped_frames=df["frame_id"].nunique() - len(true),
                   n_attention_replay_mismatches=int(df["skip_reason"].eq("attention replay mismatch").sum()),
                   **csi(valid), csi_ci=csi_ci(valid, n_resamples=p["bootstrap_resamples"], seed=cell.seed),
                   adherence=rates.to_dict("records"), d50_m=d50(rates),
                   adherence_0_15=float((first_three["rate"] * first_three["n"]).sum() / count) if count else None,
                   offline_proxy=commitment_gap_by_speed(valid, p["junction_bins_m"]).to_dict("records"),
                   max_area_k=int(valid["max_area_k"].max()),
                   budget_error=abs(summary["rho_llm_realized"] - cell.rho),
                   ms_per_frame=float(true["ms"].mean()), ms_source="wall-clock",
                   audit_ms_per_frame=float(true["audit_ms"].mean()))
    return _json_safe(summary)


def main(argv=None, *, adapter_factory=_default_adapter, source_factory=_source):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--final", action="store_true", help="Run the Phase 2 final comparison")
    parser.add_argument("--baseline-run", type=Path, help="Phase 1 run used to choose the baseline")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, overrides=args.overrides)
    if not cfg["causal"].get("deterministic_decoding", True):
        raise ValueError("M4 requires deterministic greedy decoding")
    audit = final_grid_options(cfg, args.baseline_run) if args.final else cfg["calibration"]["audit"]
    p = {**cfg["causal"]["phase0"], **audit, "route_as": "command"}
    resolve_dtype(p["dtype"])
    cfg["calibration"]["audit"]["replay_ade_m"] = float(p["replay_ade_m"])
    cells = m4_cells(p, cfg["experiment"]["default_seed"])
    commit = get_git_commit()
    run_id = p.get("run_id") or time.strftime("m4_%Y%m%d_%H%M%S")
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("run_id must be a single folder name")
    run_dir = Path(p["results_dir"]) / run_id
    records = list(source_factory(p))
    ids = [rec.frame_id for rec in records]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("M4 requires a nonempty sample with unique frame IDs")
    if not any(int(rec.command) in JUNCTION_SWAPS for rec in records):
        raise ValueError("The M4 sample contains no junction commands (1, 2, 3)")
    sample = Path(p["frames_csv"])
    phase = "phase2" if args.final else "phase1"
    meta = {"config": cfg, "git_commit": commit, "frame_ids": ids,
            "checkpoint_identity": checkpoint_identity(p["checkpoint"]),
            "sample_sha256": hashlib.sha256(sample.read_bytes()).hexdigest() if sample.is_file() else None}
    if any(c.model in SPLIT_METHODS for c in cells):
        meta["split_checkpoint_identity"] = checkpoint_identity(cfg["vision"].get("checkpoint_path"))
    if args.final:
        meta.update(phase=phase, cells=[c.cell_id for c in cells])
    install_winlock()
    import fcntl

    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            _check_grid_meta(run_dir / "run_meta.json", meta)
            _run(run_dir, run_id, commit, cfg, p, cells, records, adapter_factory, phase)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    print(f"Wrote {run_dir / 'summary.json'}", flush=True)
    return 0


def _run(run_dir, run_id, commit, cfg, p, cells, records, adapter_factory, phase):
    base, refs, summaries = None, {}, []
    backend, checked = None, set()
    logged = {row["run_id"] for row in read_experiment_log(p["log_csv"])}
    for cell in cells:
        out = run_dir / cell.cell_id / "frames.parquet"
        if not out.exists():
            if base is None:
                base = adapter_factory(p)
                if base.route_as != "command":
                    raise ValueError("M4 requires the SimLingo command prompt")
            if cell.model in SPLIT_METHODS:
                if backend is None:
                    backend = load_split_backend(base, cfg)
                method = cell.model.split("+")[0]
                if method not in checked:
                    sample = next(r for r in records if int(r.command) in JUNCTION_SWAPS)
                    check_dense_split(base, method, backend, sample, cfg, cell.seed)
                    checked.add(method)
                adapter = build_m4_adapter(cell.model, base, cell.rho, cfg, seed=cell.seed, split_backend=backend)
            else:
                adapter = build_m4_adapter(cell.model, base, cell.rho, cfg, seed=cell.seed)
            if abs(adapter.num_image_tokens - cell.rho * base.num_image_tokens) > 3:
                raise ValueError(f"Budget outside one merge unit for {cell.cell_id}")
            parts = RunParts(run_dir, cell.cell_id, {"git_commit": commit, "cell": vars(cell)},
                             flush_every=p["flush_every"], required_fields=AUDIT_ROW_FIELDS)
            done = parts.done_ids()
            print(f"{cell.cell_id}: {len(done)}/{len(records)} frames saved", flush=True)
            with deterministic_mode(cell.seed):
                for rec in records:
                    if rec.frame_id in done:
                        continue
                    started = time.perf_counter()
                    rows = audit_frame(adapter, rec, ref_action=refs.get(rec.frame_id), cfg=cfg,
                                       capture=p["capture_attention"])
                    rows[0]["audit_ms"] = (time.perf_counter() - started) * 1000
                    for row in rows:
                        row.update(method=cell.model, seed=cell.seed, rho_target=cell.rho, git_commit=commit,
                                   run_id=f"{run_id}/{cell.cell_id}")
                    parts.add(rec.frame_id, rows)
            parts.finalize()
        df = pd.read_parquet(out)
        if cell.model == "vanilla":
            refs = {r.frame_id: Action(q_p=json.loads(r.q_p), q_w=json.loads(r.q_w))
                    for r in df[df["q_p"].notna()].itertuples()}
        summary = _summarize(df, cell, p)
        summaries.append(summary)
        row_id = f"{run_id}/{cell.cell_id}"
        if row_id not in logged:
            log_experiment_run(run_id=row_id, member="M4", phase=phase, method=cell.model, seed=cell.seed,
                               split=f"junction_{len(records)}", rho=cell.rho, ade=summary["ade_p"],
                               fde=summary["fde_p"], budget_error=summary["budget_error"],
                               ms_per_frame=summary["ms_per_frame"], kv_cache_mb=summary["kv_cache_mb"],
                               csv_path=p["log_csv"], git_commit=commit, git_dirty=is_git_dirty(),
                               notes=json.dumps({k: summary[k] for k in ("csi", "d50_m", "attn_cmd",
                                                                          "audit_ms_per_frame")}))
    _atomic_json(run_dir / "summary.json", {"run_id": run_id, "git_commit": commit, "phase": phase,
                                           "best_baseline": cfg["calibration"].get("final", {}).get("best_baseline"),
                                           "cells": summaries,
                                           "estimated_audit_hours": sum(s["audit_ms_per_frame"] for s in summaries)
                                           * p["n_frames"] / 3_600_000})


if __name__ == "__main__":
    raise SystemExit(main())
