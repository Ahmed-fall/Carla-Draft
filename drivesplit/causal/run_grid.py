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
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from drivesplit.causal import grid as G  # noqa: E402
from drivesplit.causal import labels as L  # noqa: E402
from drivesplit.causal import text as T  # noqa: E402
from drivesplit.causal.checkpoint import RunParts  # noqa: E402
from drivesplit.causal.determinism import deterministic_mode, resolve_dtype  # noqa: E402
from drivesplit.causal.donors import DONOR_OPS, DonorPool  # noqa: E402
from drivesplit.causal.follow_through import FollowThroughRule  # noqa: E402
from drivesplit.causal.io import summary_row_phase1  # noqa: E402
from drivesplit.causal.phase1 import phase1_rows, run_phase1_frame, summarize  # noqa: E402
from drivesplit.causal.run_audit import _default_adapter, _default_source  # noqa: E402
from drivesplit.causal.run_phase1 import _default_pool, _json_safe  # noqa: E402
from drivesplit.config import load_config  # noqa: E402


def _default_cell_adapter(base: Any, cell: G.Cell) -> Any:
    if cell.model == "vanilla":
        return base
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
    cell_adapter_factory: Callable[[Any, G.Cell], Any] = _default_cell_adapter,
    source_factory: Callable[[Dict[str, Any]], Iterable[Any]] = _default_source,
    lexicon_factory: Callable[[], L.Lexicon] = L.load_lexicon,
    bank_factory: Callable[[], T.TemplateBank] = T.load_template_bank,
    pool_factory: Callable[[Dict[str, Any]], Iterable[Any]] = _default_pool,
) -> int:
    ap = argparse.ArgumentParser(description="M5 Phase-1 grid: models x rho x condition x mask_mode x seed")
    ap.add_argument("--config", default=None)
    ap.add_argument("overrides", nargs="*", help="e.g. causal.grid.num_frames=50 causal.grid.seeds=42")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, overrides=args.overrides)
    causal = cfg["causal"]
    if not causal.get("deterministic_decoding", True):
        raise ValueError("The audit uses greedy decoding only; deterministic_decoding must be true")
    p = {**causal.get("phase0", {}), **(causal.get("phase1") or {}), **(causal.get("grid") or {})}
    dtype = str(p["dtype"])
    resolve_dtype(dtype)
    donor_rule = p.get("donor_rule")
    ops = G.grid_ops(p.get("ops"), donor_rule)
    conditions = G.check_conditions(p.get("conditions") or G.DEFAULT_CONDITIONS)
    cells = G.grid_cells(p["models"], p.get("rhos"), p["seeds"])
    modes_by_cell = {c.cell_id: G.cell_mask_modes(c, p.get("mask_modes")) for c in cells}
    ft_rule = FollowThroughRule.from_config(p.get("follow_through"))
    n_resamples = int(p.get("bootstrap_resamples", 0) or 0)
    n_frames = int(p["num_frames"])
    from drivesplit.causal.winlock import install as _fcntl_on_windows

    _fcntl_on_windows()  # M6's logger imports fcntl (Unix only)
    from drivesplit.utils.git_info import get_git_commit, is_git_dirty

    grid_id = p.get("grid_id") or f"m5_grid_{dtype}_{time.strftime('%Y%m%d_%H%M%S')}"
    gdir = Path(p["results_dir"]) / grid_id
    git_commit = get_git_commit()
    settings = {"ops": ops, "donor_rule": donor_rule, "conditions": conditions,
                "route_as": str(p.get("route_as") or "target_point"),
                "follow_through_rule": None if ft_rule is None else vars(ft_rule), "dtype": dtype,
                "num_frames": n_frames, "max_new_tokens": p.get("max_new_tokens"),
                "checkpoint": p.get("checkpoint"), "sample_csv": p.get("sample_csv")}
    _check_grid_meta(gdir / "grid_meta.json", {**settings, "cells": [c.cell_id for c in cells],
                                                "mask_modes": modes_by_cell})
    print(f"grid_id={grid_id}: {len(cells)} cells, conditions={conditions} (rerun with "
          f"causal.grid.grid_id={grid_id} to resume)", flush=True)

    lexicon, bank = lexicon_factory(), bank_factory()
    pool = DonorPool(list(pool_factory(p)), lexicon) if any(op in DONOR_OPS for op in ops) else None
    base = None
    split = f"phase0_sample_{n_frames}"
    for ci, cell in enumerate(cells):
        cdir = gdir / cell.cell_id
        modes = modes_by_cell[cell.cell_id]
        if (cdir / "frames.parquet").exists():
            print(f"[cell {ci + 1}/{len(cells)}] {cell.cell_id}: finished, skipped", flush=True)
            continue
        if base is None:
            base = adapter_factory(p)
            if getattr(base, "route_as", "target_point") != settings["route_as"]:
                raise ValueError(f"adapter uses route_as={getattr(base, 'route_as', 'target_point')!r}, "
                                 f"config says {settings['route_as']!r}")
        adapter = cell_adapter_factory(base, cell)
        full_tokens = int(getattr(adapter, "full_tokens", None) or base.num_image_tokens)
        run_id = f"{grid_id}/{cell.cell_id}"
        parts = RunParts(gdir, cell.cell_id, {**settings, "model": cell.model, "rho": cell.rho,
                                             "seed": cell.seed, "mask_modes": modes, "git_commit": git_commit},
                         flush_every=int(p.get("flush_every", 25) or 25))
        done = parts.done_ids()
        print(f"[cell {ci + 1}/{len(cells)}] {cell.cell_id}: mask_modes={modes} ({len(done)} frames saved)",
              flush=True)
        with deterministic_mode(cell.seed):
            for i, rec in enumerate(source_factory(p)):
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
                                            rho_target=cell.rho, full_tokens=full_tokens)
                parts.add(rec.frame_id, rows)
                print(f"  [{i + 1}] {rec.frame_id} rows={len(rows)}", flush=True)
        rows = parts.load_rows()
        if not rows:
            raise RuntimeError(f"No frames were processed in {cell.cell_id}")
        out_path = parts.finalize(rows)
        summaries = _summarize_cell(rows, cell, conditions, modes, n_resamples)
        for s in summaries.values():
            s.update({"model": cell.model, "dtype": dtype, "donor_rule": donor_rule, "route_as": settings["route_as"],
                      "follow_through_rule": settings["follow_through_rule"]})
        (Path(out_path).parent / "summary.json").write_text(json.dumps(_json_safe(
            {"grid_id": grid_id, "cell_id": cell.cell_id, "model": cell.model, "rho": cell.rho, "seed": cell.seed,
             "git_commit": git_commit, **settings, "summaries": summaries}), indent=2), encoding="utf-8")
        for key, s in summaries.items():
            cond, mm = key.split("/")
            summary_row_phase1(s, run_id=f"{run_id}/{key}", seed=cell.seed, ms_per_frame=s["ms_per_frame"],
                               csv_path=p["log_csv"], git_commit=git_commit, git_dirty=is_git_dirty(),
                               split=split, rho=cell.rho, condition=cond, mask_mode=mm,
                               rho_realized=s["rho_llm_realized"])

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
