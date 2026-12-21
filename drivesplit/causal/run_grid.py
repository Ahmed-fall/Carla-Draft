"""M5 Phase-1 grid CLI (handoff Phase 1 item 5): models x rho x condition x mask_mode x seed.

    python -m drivesplit.causal.run_grid [--config config.yaml] [section.key=value ...]

Settings come from ``causal.grid``; any key it leaves out is taken from ``causal.phase1``, then
``causal.phase0`` (checkpoint, data, dtype, donor_rule, follow-through, ...). The model is loaded
once; each cell (model, rho, seed; see grid.py) is one resumable run under
``results/<grid_id>/<cell_id>/`` (frames.parquet, summary.json with one summary per
condition/mask_mode). Rerunning with the same grid_id skips finished cells and resumes the
unfinished one. ``results/<grid_id>/grid_summary.csv`` (long format, grid.GRID_FIELDS) is rebuilt
from all finished cells at the end; experiment_log.csv gets one row per cell x condition x mask_mode.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import time
from itertools import chain
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from drivesplit.budget import VIT_TOKENS_PER_TILE
from drivesplit.causal import grid as G
from drivesplit.causal import labels as L
from drivesplit.causal import text as T
from drivesplit.causal.checkpoint import (
    RunParts,
    checkpoint_identity,
    read_parquet_rows,
)
from drivesplit.causal.data import Phase0FrameSource
from drivesplit.causal.determinism import deterministic_mode, resolve_dtype
from drivesplit.causal.donors import DONOR_OPS, DonorPool
from drivesplit.causal.follow_through import FollowThroughRule
from drivesplit.causal.io import summary_row_phase1
from drivesplit.causal.phase1 import phase1_rows, run_phase1_frame, summarize
from drivesplit.causal.run_audit import _default_adapter, _default_source
from drivesplit.causal.run_phase1 import _default_pool, _json_safe
from drivesplit.config import load_config


def _default_cell_adapter(base: Any, cell: G.Cell, cfg: Optional[Dict[str, Any]] = None) -> Any:
    if cell.model == "vanilla":
        return base
    if cell.model != "random_split":
        from drivesplit.calibration.adapters import build_m4_adapter

        return build_m4_adapter(cell.model, base, cell.rho, cfg or load_config(), seed=cell.seed)
    from drivesplit.causal.adapters.random_split import RandomSplitAdapter

    return RandomSplitAdapter.from_adapter(base, rho=cell.rho, seed=cell.seed)


def _check_grid_meta(path: Path, meta: Dict[str, Any]) -> None:
    meta = json.loads(json.dumps(meta, sort_keys=True, default=str))
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        diff = sorted(k for k in set(old) | set(meta) if old.get(k) != meta.get(k))
        if diff:
            raise ValueError(f"grid {path.parent.name} exists with other settings ({', '.join(diff)}); "
                             "use a new grid_id")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")


def unique_records(records: Iterable[Any]) -> Iterator[Any]:
    """Yield records in order, dropping any whose frame_id was already seen (first copy wins).

    ``--m4`` chains the sample with ``causal.grid_m4.follow_road_csv``; a frame in both would
    otherwise be saved twice (RunParts refuses that) and drawn twice as a donor.
    """
    seen = set()
    for rec in records:
        if rec.frame_id not in seen:
            seen.add(rec.frame_id)
            yield rec


def _median_or_none(vals: List[Any]) -> Optional[float]:
    vals = [float(v) for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def _summarize_cell(rows: List[Dict[str, Any]], cell: G.Cell, conditions: List[str], modes: List[str],
                    n_resamples: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for cond in conditions:
        for mm in modes:
            sub = [r for r in rows if r["condition"] == cond and r["mask_mode"] == mm]
            if not sub:
                continue
            s = summarize(sub, n_resamples=n_resamples, seed=cell.seed)
            s["rho_llm_realized"] = _median_or_none([r["rho_llm_realized"] for r in sub])
            s["ms_per_frame"] = sum(float(r["ms_per_frame"]) for r in sub) / s["n_frames"]
            out[f"{cond}/{mm}"] = s
    return out


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    adapter_factory: Callable[[Dict[str, Any]], Any] = _default_adapter,
    cell_adapter_factory: Optional[Callable[[Any, G.Cell], Any]] = None,
    source_factory: Callable[[Dict[str, Any]], Iterable[Any]] = _default_source,
    lexicon_factory: Callable[[], L.Lexicon] = L.load_lexicon,
    bank_factory: Callable[[], T.TemplateBank] = T.load_template_bank,
    pool_factory: Callable[[Dict[str, Any]], Iterable[Any]] = _default_pool,
) -> int:
    ap = argparse.ArgumentParser(description="M5 Phase-1 grid: models x rho x condition x mask_mode x seed")
    ap.add_argument("--config", default=None)
    ap.add_argument("--m4", action="store_true", help="Use M4's matched-budget cells and CIS interventions")
    ap.add_argument("--final", action="store_true", help="Use the Phase 2 final grid with --m4")
    ap.add_argument("--baseline-run", type=Path, help="Phase 1 run used to choose the baseline")
    ap.add_argument("overrides", nargs="*", help="e.g. causal.grid.num_frames=50 causal.grid.seeds=42")
    args = ap.parse_args(argv)
    if args.final and not args.m4:
        ap.error("--final requires --m4")

    cfg = load_config(args.config, overrides=args.overrides)
    causal = cfg["causal"]
    if not causal.get("deterministic_decoding", True):
        raise ValueError("The audit uses greedy decoding only; deterministic_decoding must be true")
    p = {**causal.get("phase0", {}), **(causal.get("phase1") or {}), **(causal.get("grid") or {})}
    split_methods = ()
    if args.m4:
        from drivesplit.calibration.adapters import (
            SPLIT_METHODS,
            build_m4_adapter,
            load_split_backend,
        )
        from drivesplit.calibration.run_m4 import final_grid_options, m4_cells

        split_methods = SPLIT_METHODS
        audit = final_grid_options(cfg, args.baseline_run) if args.final else cfg["calibration"]["audit"]
        p = {**causal["phase0"], **causal["phase1"], "route_as": "command", "dtype": audit["dtype"],
             "sample_csv": audit["frames_csv"], "data_root": audit["data_root"],
             "num_frames": audit.get("num_frames") or audit["n_frames"],
             "bootstrap_resamples": audit["bootstrap_resamples"], **causal["grid_m4"]}
        cells = m4_cells({**audit, **{k: p[k] for k in ("methods", "rhos", "seeds") if k in p}},
                         cfg["experiment"]["default_seed"])
        split_modes = list(dict.fromkeys(["none", *G._as_list(p.get("mask_modes"))]))
        if set(split_modes).difference(G.MASK_MODES):
            raise ValueError(f"Unknown M4 CIS mask mode in {split_modes}")
        modes_by_cell = {c.cell_id: split_modes if c.model in split_methods else ["none"] for c in cells}
    else:
        cells = G.grid_cells(p["models"], p.get("rhos"), p["seeds"])
        modes_by_cell = {c.cell_id: G.cell_mask_modes(c, p.get("mask_modes")) for c in cells}
    dtype = str(p["dtype"])
    resolve_dtype(dtype)
    donor_rule = p.get("donor_rule")
    ops = G.grid_ops(p.get("ops"), donor_rule)
    conditions = G.check_conditions(p.get("conditions") or G.DEFAULT_CONDITIONS)
    ft_rule = FollowThroughRule.from_config(p.get("follow_through"))
    n_resamples = int(p.get("bootstrap_resamples", 0) or 0)
    n_frames = int(p["num_frames"])
    from drivesplit.causal.winlock import install as _fcntl_on_windows

    _fcntl_on_windows()  # M6's logger imports fcntl (Unix only)
    from drivesplit.utils.experiment_logger import read_experiment_log
    from drivesplit.utils.git_info import get_git_commit, is_git_dirty

    prefix = "m4_cis" if args.m4 else "m5_grid"
    grid_id = p.get("grid_id") or f"{prefix}_{dtype}_{time.strftime('%Y%m%d_%H%M%S')}"
    gdir = Path(p["results_dir"]) / grid_id
    git_commit = get_git_commit()
    settings = {"ops": ops, "donor_rule": donor_rule, "conditions": conditions,
                "route_as": str(p.get("route_as") or "target_point"),
                "follow_through_rule": None if ft_rule is None else vars(ft_rule), "dtype": dtype,
                "num_frames": n_frames, "max_new_tokens": p.get("max_new_tokens"),
                "checkpoint": p.get("checkpoint"), "sample_csv": p.get("sample_csv")}
    if args.m4:
        sample = Path(p["sample_csv"])
        road = Path(p["follow_road_csv"]) if p.get("follow_road_csv") else None
        sample_size = None
        if sample.is_file():
            with sample.open(newline="", encoding="utf-8") as index:
                sample_size = sum(1 for _ in csv.DictReader(index))
        settings.update(git_commit=git_commit, baselines=cfg["calibration"]["baselines"], data_root=p["data_root"],
                        bootstrap_resamples=n_resamples,
                        checkpoint_identity=checkpoint_identity(p["checkpoint"]),
                        sample_size=sample_size,
                        sample_sha256=hashlib.sha256(sample.read_bytes()).hexdigest() if sample.is_file() else None,
                        follow_road_csv=str(road) if road else None,
                        follow_road_sha256=hashlib.sha256(road.read_bytes()).hexdigest() if road else None,
                        **{k: p.get(k) for k in ("device", "hydra_config", "pretrained_dir")})
        if any(c.model in split_methods for c in cells):
            settings.update(split_checkpoint=cfg["vision"].get("checkpoint_path"),
                            split_checkpoint_identity=checkpoint_identity(cfg["vision"].get("checkpoint_path")),
                            split_backend_factory=cfg["calibration"]["final"].get("split_backend_factory"))
    _check_grid_meta(gdir / "grid_meta.json", {**settings, "cells": [c.cell_id for c in cells],
                                                "mask_modes": modes_by_cell})
    grid_section = "grid_m4" if args.m4 else "grid"
    print(f"grid_id={grid_id}: {len(cells)} cells, conditions={conditions} (rerun with "
          f"causal.{grid_section}.grid_id={grid_id} to resume)", flush=True)

    lexicon, bank = lexicon_factory(), bank_factory()
    extra_records = list(Phase0FrameSource(road, p["data_root"])) if args.m4 and road else []
    if any(r.command != 4 for r in extra_records):
        raise ValueError("causal.grid_m4.follow_road_csv must contain only command-4 records")
    if any(op in DONOR_OPS for op in ops):
        pool = DonorPool(list(unique_records(chain(pool_factory(p), extra_records))), lexicon)
    else:
        pool = None
    base = backend = None
    logged = {row["run_id"] for row in read_experiment_log(p["log_csv"])}
    split = f"m4_junction_{n_frames}" if args.m4 else f"phase0_sample_{n_frames}"
    for ci, cell in enumerate(cells):
        cdir = gdir / cell.cell_id
        modes = modes_by_cell[cell.cell_id]
        out = cdir / "frames.parquet"
        summary_path = cdir / "summary.json"
        run_id = f"{grid_id}/{cell.cell_id}"
        if out.is_file() and summary_path.is_file():
            print(f"[cell {ci + 1}/{len(cells)}] {cell.cell_id}: finished, skipped", flush=True)
            continue
        if out.is_file():
            rows = read_parquet_rows([out])
        else:
            if base is None:
                base = adapter_factory(p)
                if getattr(base, "route_as", "target_point") != settings["route_as"]:
                    raise ValueError(f"adapter uses route_as={getattr(base, 'route_as', 'target_point')!r}, "
                                     f"config says {settings['route_as']!r}")
            if cell_adapter_factory:
                adapter = cell_adapter_factory(base, cell)
            elif cell.model in split_methods:
                if backend is None:
                    backend = load_split_backend(base, cfg)
                adapter = build_m4_adapter(cell.model, base, cell.rho, cfg, seed=cell.seed, split_backend=backend)
            else:
                adapter = _default_cell_adapter(base, cell, cfg)
            full_tokens = int(getattr(adapter, "full_tokens", None) or base.num_image_tokens)
            full_vit = int(adapter.n_tiles) * VIT_TOKENS_PER_TILE
            parts = RunParts(gdir, cell.cell_id, {**settings, "model": cell.model, "rho": cell.rho,
                                                 "seed": cell.seed, "mask_modes": modes, "git_commit": git_commit},
                             flush_every=int(p.get("flush_every", 25) or 25))
            done = parts.done_ids()
            print(f"[cell {ci + 1}/{len(cells)}] {cell.cell_id}: mask_modes={modes} ({len(done)} frames saved)",
                  flush=True)
            with deterministic_mode(cell.seed):
                for i, rec in enumerate(unique_records(chain(source_factory(p), extra_records))):
                    if rec.frame_id in done:
                        continue
                    rows: List[Dict[str, Any]] = []
                    for cond in conditions:
                        for mm in modes:
                            fp = run_phase1_frame(adapter, rec, ops=ops, seed=cell.seed, lexicon=lexicon, bank=bank,
                                                  donor_pool=pool, donor_rule=donor_rule, ft_rule=ft_rule,
                                                  condition=cond, mask_mode=mm)
                            rows += phase1_rows(fp, run_id=run_id, git_commit=git_commit, seed=cell.seed,
                                                model=cell.model, scenario_name=rec.scenario,
                                                gt_commentary=rec.commentary, lexicon=lexicon,
                                                rho_target=cell.rho, full_tokens=full_tokens,
                                                full_vit_tokens=full_vit)
                    parts.add(rec.frame_id, rows)
                    print(f"  [{i + 1}] {rec.frame_id} rows={len(rows)}", flush=True)
            rows = parts.load_rows()
            if not rows:
                raise RuntimeError(f"No frames were processed in {cell.cell_id}")
            parts.finalize(rows)
        # a rebuilt cell (frames.parquet without summary.json) keeps the commit that produced its frames
        cell_commit = str(rows[0]["git_commit"])
        summaries = _summarize_cell(rows, cell, conditions, modes, n_resamples)
        for s in summaries.values():
            s.update({"model": cell.model, "dtype": dtype, "donor_rule": donor_rule, "route_as": settings["route_as"],
                      "follow_through_rule": settings["follow_through_rule"]})
        for key, s in summaries.items():
            if f"{run_id}/{key}" in logged:
                continue
            cond, mm = key.split("/")
            summary_row_phase1(s, run_id=f"{run_id}/{key}", seed=cell.seed, ms_per_frame=s["ms_per_frame"],
                               csv_path=p["log_csv"], git_commit=cell_commit, git_dirty=is_git_dirty(),
                               split=split, rho=cell.rho, condition=cond, mask_mode=mm,
                               rho_realized=s["rho_llm_realized"])
        tmp = summary_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(_json_safe(
            {"grid_id": grid_id, "cell_id": cell.cell_id, "model": cell.model, "rho": cell.rho, "seed": cell.seed,
             **settings, "git_commit": cell_commit, "summaries": summaries}), indent=2), encoding="utf-8")
        tmp.replace(summary_path)

    long: List[Dict[str, Any]] = []
    for cell in cells:
        sp = gdir / cell.cell_id / "summary.json"
        if not sp.exists():
            continue
        for key, s in json.loads(sp.read_text(encoding="utf-8"))["summaries"].items():
            cond, mm = key.split("/")
            long += G.long_rows(s, grid_id=grid_id, cell=cell, condition=cond, mask_mode=mm,
                                rho_llm_realized=s.get("rho_llm_realized"))
    out_csv = gdir / "grid_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(G.GRID_FIELDS))
        w.writeheader()
        w.writerows(long)
    print(json.dumps({"grid_id": grid_id, "cells": len(cells), "grid_summary": str(out_csv), "rows": len(long)},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
