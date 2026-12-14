"""M5 Phase-1 CLI: offline intervention audit (handoff Section 5) on one model.

    python -m drivesplit.causal.run_phase1 [--config config.yaml] [section.key=value ...]

Settings come from ``causal.phase1``; any key it leaves out is taken from ``causal.phase0``
(checkpoint, data, dtype, ...). Writes results/<run_id>/frames.parquet (one row per frame x
intervention x commentary mode) and results/<run_id>/summary.json. No row goes to
experiment_log.csv yet: rho/MS are reported under both CAM_BLANK denominator modes until
metrics.md C.4 is decided.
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
from drivesplit.causal import text as T  # noqa: E402
from drivesplit.causal.determinism import deterministic_mode, resolve_dtype  # noqa: E402
from drivesplit.causal.io import write_frames  # noqa: E402
from drivesplit.causal.phase1 import PHASE1_OPS, check_ops, phase1_rows, run_phase1_frame, summarize  # noqa: E402
from drivesplit.causal.run_audit import _default_adapter, _default_source  # noqa: E402
from drivesplit.config import load_config  # noqa: E402


def _ops(value: Any) -> List[str]:
    if value is None:
        return list(PHASE1_OPS)
    if isinstance(value, str):
        value = [v for v in value.replace(" ", "").split(",") if v]
    return check_ops(value)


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
    ops = _ops(p.get("ops"))
    from drivesplit.utils.git_info import get_git_commit

    adapter = adapter_factory(p)
    run_id = p.get("run_id") or f"m5_phase1_{adapter.name}_{dtype}_s{seed}_{time.strftime('%Y%m%d_%H%M%S')}"
    git_commit = get_git_commit()
    lexicon, bank = lexicon_factory(), bank_factory()

    rows: List[Dict[str, Any]] = []
    with deterministic_mode(seed):
        for i, rec in enumerate(source_factory(p)):
            fp = run_phase1_frame(adapter, rec, ops=ops, seed=seed, lexicon=lexicon, bank=bank)
            rows += phase1_rows(fp, run_id=run_id, git_commit=git_commit, seed=seed, model=adapter.name,
                                scenario_name=rec.scenario, gt_commentary=rec.commentary, lexicon=lexicon)
            n_skip = sum(o.skipped is not None for o in fp.outcomes)
            print(f"[{i + 1}] {fp.frame_id} label={fp.decision_label} ops={len(fp.outcomes)} skipped={n_skip} "
                  f"| {fp.gen.text!r}", flush=True)
    if not rows:
        raise RuntimeError("No frames were processed")

    out_path = write_frames(rows, p["results_dir"], run_id)
    summary = {"run_id": run_id, "git_commit": git_commit, "seed": seed, "dtype": dtype, "model": adapter.name,
               "ops": ops,
               **summarize(rows, n_resamples=int(p.get("bootstrap_resamples", 0) or 0), seed=seed)}
    summary_path = Path(out_path).parent / "summary.json"
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2), encoding="utf-8")
    print(json.dumps({"run_id": run_id, "frames": str(out_path), "summary": str(summary_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
