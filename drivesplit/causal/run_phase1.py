"""M5 Phase-1 CLI: offline intervention audit (handoff Section 5) on one model.

    python -m drivesplit.causal.run_phase1 [--config config.yaml] [section.key=value ...]

Settings come from ``causal.phase1``; any key it leaves out is taken from ``causal.phase0``
(checkpoint, data, dtype, ...). Writes results/<run_id>/frames.parquet (one row per frame x
intervention x commentary mode), results/<run_id>/summary.json and one summary row to
experiment_log.csv (headline: CAM_BLANK regen denominator, metrics.md C.4; other mode pairings
stay in summary.json). SWAP / ES_SWAP_* run only when causal.phase1.donor_rule is set
(metrics.md C.1); the donor pool is the whole sample.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from drivesplit.causal import labels as L  # noqa: E402
from drivesplit.causal.checkpoint import RunParts, read_parquet_rows  # noqa: E402
from drivesplit.causal import text as T  # noqa: E402
from drivesplit.causal.determinism import deterministic_mode, resolve_dtype  # noqa: E402
from drivesplit.causal.io import summary_row_phase1  # noqa: E402
from drivesplit.causal.donors import DONOR_OPS, DonorPool  # noqa: E402
from drivesplit.causal.follow_through import FollowThroughRule  # noqa: E402
from drivesplit.causal.phase1 import check_ops, default_ops, phase1_rows, run_phase1_frame, summarize  # noqa: E402
from drivesplit.causal.run_audit import _default_adapter, _default_source  # noqa: E402
from drivesplit.config import load_config  # noqa: E402


def _ops(value: Any, donor_rule: Optional[str]) -> List[str]:
    if value is None:
        return default_ops(donor_rule)
    if isinstance(value, str):
        value = [v for v in value.replace(" ", "").split(",") if v]
    return check_ops(value, donor_rule)


def _default_pool(p: Dict[str, Any]) -> Iterable[Any]:
    """Donors come from the whole sample, whatever num_frames is."""
    from drivesplit.causal.data import Phase0FrameSource

    return Phase0FrameSource(p["sample_csv"], p["data_root"])


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    adapter_factory: Callable[[Dict[str, Any]], Any] = _default_adapter,
    source_factory: Callable[[Dict[str, Any]], Iterable[Any]] = _default_source,
    lexicon_factory: Callable[[], L.Lexicon] = L.load_lexicon,
    bank_factory: Callable[[], T.TemplateBank] = T.load_template_bank,
    pool_factory: Callable[[Dict[str, Any]], Iterable[Any]] = _default_pool,
) -> int:
    ap = argparse.ArgumentParser(description="M5 Phase-1 offline intervention audit")
    ap.add_argument("--config", default=None)
    ap.add_argument("overrides", nargs="*", help="e.g. causal.phase1.num_frames=5 causal.phase1.ops=NEGATE,DELETE")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, overrides=args.overrides)
    causal = cfg["causal"]
    if not causal.get("deterministic_decoding", True):
        raise ValueError("The audit uses greedy decoding only; deterministic_decoding must be true")
    p = {**causal.get("phase0", {}), **(causal.get("phase1") or {})}
    seed, dtype = int(p["seed"]), str(p["dtype"])
    resolve_dtype(dtype)
    donor_rule = p.get("donor_rule")
    ops = _ops(p.get("ops"), donor_rule)
    ft_rule = FollowThroughRule.from_config(p.get("follow_through"))
    from drivesplit.causal.winlock import install as _fcntl_on_windows

    _fcntl_on_windows()  # M6's logger imports fcntl (Unix only)
    from drivesplit.utils.experiment_logger import read_experiment_log
    from drivesplit.utils.git_info import get_git_commit, is_git_dirty

    if p.get("run_id"):
        finished = Path(p["results_dir"]) / str(p["run_id"]) / "frames.parquet"
        if finished.is_file():  # frames done but the summary or log step failed: finish it from the parquet
            if (finished.parent / "summary.json").is_file() and str(p["run_id"]) in {
                    r["run_id"] for r in read_experiment_log(p["log_csv"])}:
                raise FileExistsError(f"{finished} exists: run {p['run_id']} is finished; use a new run_id")
            rows = read_parquet_rows([finished])
            meta = json.loads((finished.parent / "run_meta.json").read_text(encoding="utf-8"))
            print(f"run_id={p['run_id']}: frames.parquet exists; writing the missing summary/log row", flush=True)
            return _write_summary_and_log(  # the run's own settings and the commit of its frames
                rows, finished, p, run_id=str(p["run_id"]), git_commit=str(rows[0]["git_commit"]),
                seed=int(meta["seed"]), dtype=str(meta["dtype"]), model=str(meta["model"]),
                route_as=str(meta.get("route_as") or "target_point"), ops=list(meta["ops"]),
                donor_rule=meta.get("donor_rule"), ft_rule=meta.get("follow_through_rule"),
                is_git_dirty=is_git_dirty)

    adapter = adapter_factory(p)
    run_id = p.get("run_id") or f"m5_phase1_{adapter.name}_{dtype}_s{seed}_{time.strftime('%Y%m%d_%H%M%S')}"
    git_commit = get_git_commit()
    lexicon, bank = lexicon_factory(), bank_factory()
    pool = DonorPool(list(pool_factory(p)), lexicon) if any(op in DONOR_OPS for op in ops) else None

    route_as = getattr(adapter, "route_as", "target_point")
    meta = {"ops": ops, "donor_rule": donor_rule, "seed": seed, "dtype": dtype, "model": adapter.name,
            "route_as": route_as,
            "follow_through_rule": None if ft_rule is None else vars(ft_rule),
            "max_new_tokens": p.get("max_new_tokens"), "checkpoint": p.get("checkpoint"),
            "sample_csv": p.get("sample_csv"), "git_commit": git_commit}
    parts = RunParts(p["results_dir"], run_id, meta, flush_every=int(p.get("flush_every", 25) or 25))
    done = parts.done_ids()
    print(f"run_id={run_id} ({len(done)} frames already saved; to resume after a crash rerun with "
          f"causal.phase1.run_id={run_id})", flush=True)
    with deterministic_mode(seed):
        for i, rec in enumerate(source_factory(p)):
            if rec.frame_id in done:
                continue
            fp = run_phase1_frame(adapter, rec, ops=ops, seed=seed, lexicon=lexicon, bank=bank,
                                  donor_pool=pool, donor_rule=donor_rule, ft_rule=ft_rule)
            parts.add(fp.frame_id, phase1_rows(fp, run_id=run_id, git_commit=git_commit, seed=seed,
                                               model=adapter.name, scenario_name=rec.scenario,
                                               gt_commentary=rec.commentary, lexicon=lexicon))
            n_skip = sum(o.skipped is not None for o in fp.outcomes)
            print(f"[{i + 1}] {fp.frame_id} label={fp.decision_label} ops={len(fp.outcomes)} skipped={n_skip} "
                  f"| {fp.gen.text!r}", flush=True)
    rows = parts.load_rows()
    if not rows:
        raise RuntimeError("No frames were processed")

    out_path = parts.finalize(rows)
    return _write_summary_and_log(rows, out_path, p, run_id=run_id, git_commit=git_commit, seed=seed, dtype=dtype,
                                  model=adapter.name, route_as=route_as, ops=ops, donor_rule=donor_rule,
                                  ft_rule=None if ft_rule is None else vars(ft_rule), is_git_dirty=is_git_dirty)


def _write_summary_and_log(rows: List[Dict[str, Any]], out_path: Any, p: Dict[str, Any], *, run_id: str,
                           git_commit: str, seed: int, dtype: str, model: str, route_as: str, ops: List[str],
                           donor_rule: Optional[str], ft_rule: Optional[Dict[str, Any]],
                           is_git_dirty: Callable[[], bool]) -> int:
    summary = {"run_id": run_id, "git_commit": git_commit, "seed": seed, "dtype": dtype, "model": model,
               "route_as": route_as, "ops": ops, "donor_rule": donor_rule,
               "follow_through_rule": ft_rule,
               **summarize(rows, n_resamples=int(p.get("bootstrap_resamples", 0) or 0), seed=seed)}
    summary_path = Path(out_path).parent / "summary.json"
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2), encoding="utf-8")
    per_frame_ms: Dict[str, float] = {}
    for r in rows:
        per_frame_ms[r["frame_id"]] = per_frame_ms.get(r["frame_id"], 0.0) + float(r["ms_per_frame"])
    log_row = summary_row_phase1(
        summary, run_id=run_id, seed=seed, ms_per_frame=sum(per_frame_ms.values()) / len(per_frame_ms),
        csv_path=p["log_csv"], git_commit=git_commit, git_dirty=is_git_dirty(),
    )
    print(json.dumps({"run_id": run_id, "frames": str(out_path), "summary": str(summary_path),
                      "notes": log_row["notes"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
