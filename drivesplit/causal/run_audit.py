"""M5 audit CLI. Phase 0: SELF re-injection check on vanilla SimLingo.

    python -m drivesplit.causal.run_audit [--config config.yaml] [section.key=value ...]

Writes results/<run_id>/frames.parquet (one id-level and one string-level row per frame) and
one summary row to results/experiment_log.csv. Exit code 0 if the gate passes (>= 99 % of
frames with D < 1e-3 m on q_p AND q_w, string level), 2 if it fails.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

# Must be set before the first cuBLAS call for deterministic GEMMs (handoff Section 6).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from drivesplit.causal import labels as L  # noqa: E402
from drivesplit.causal.determinism import deterministic_mode, resolve_dtype  # noqa: E402
from drivesplit.causal.injection import injection_rows, run_injection_frame  # noqa: E402
from drivesplit.causal.io import summary_row_injection, write_frames  # noqa: E402
from drivesplit.causal.metrics import injection_pass_rates  # noqa: E402
from drivesplit.config import load_config  # noqa: E402


def _default_adapter(p0: Dict[str, Any]) -> Any:
    from drivesplit.causal.adapters.simlingo_adapter import load_simlingo

    return load_simlingo(
        p0["checkpoint"], device=p0["device"], dtype=resolve_dtype(p0["dtype"]),
        hydra_config=p0.get("hydra_config"), pretrained_dir=p0.get("pretrained_dir"),
        max_new_tokens=int(p0["max_new_tokens"]), route_as=str(p0.get("route_as") or "target_point"),
    )


def _default_source(p0: Dict[str, Any]) -> Iterable[Any]:
    from drivesplit.causal.data import Phase0FrameSource

    return Phase0FrameSource(p0["sample_csv"], p0["data_root"], limit=int(p0["num_frames"]))


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    adapter_factory: Callable[[Dict[str, Any]], Any] = _default_adapter,
    source_factory: Callable[[Dict[str, Any]], Iterable[Any]] = _default_source,
    lexicon_factory: Optional[Callable[[], Any]] = None,
) -> int:
    ap = argparse.ArgumentParser(description="M5 Phase-0 injection check (SELF) on vanilla SimLingo")
    ap.add_argument("--config", default=None, help="Path to config.yaml (default: repo config.yaml)")
    ap.add_argument("overrides", nargs="*", help="dot-notation overrides, e.g. causal.phase0.num_frames=5")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, overrides=args.overrides)
    causal = cfg["causal"]
    if not causal.get("deterministic_decoding", True):
        raise ValueError("The audit uses greedy decoding only (handoff Section 8); deterministic_decoding must be true")
    p0 = causal["phase0"]
    seed = int(p0["seed"])
    dtype = str(p0["dtype"])
    resolve_dtype(dtype)  # validate early
    # drivesplit.utils imports M6's logger, which needs the Unix-only fcntl module.
    from drivesplit.causal.winlock import install as _fcntl_on_windows

    _fcntl_on_windows()  # M6's logger imports fcntl (Unix only)
    from drivesplit.utils.git_info import get_git_commit, is_git_dirty

    run_id = p0.get("run_id") or f"m5_phase0_injection_{dtype}_s{seed}_{time.strftime('%Y%m%d_%H%M%S')}"
    git_commit = get_git_commit()

    adapter = adapter_factory(p0)
    # metrics.md C.9 (decided): label = leading verb of the dataset commentary (M5 lexicon), not M6's decision_lon
    lexicon = (lexicon_factory or L.load_lexicon)()
    rows: List[Dict[str, Any]] = []
    results = []
    with deterministic_mode(seed):
        for i, rec in enumerate(source_factory(p0)):
            prep = adapter.prepare(rec)
            fi = run_injection_frame(adapter, prep)
            results.append(fi)
            rows += injection_rows(
                fi, run_id=run_id, git_commit=git_commit, seed=seed, model=adapter.name,
                scenario_name=rec.scenario, decision_label=L.longitudinal_label(rec.commentary, lexicon),
                m6_decision_lon=rec.decision_lon,
            )
            print(
                f"[{i + 1}] {fi.frame_id} id={fi.res_id.passed} string={fi.res_str.passed} "
                f"max_abs={fi.res_str.max_abs_m:.3g} eos={fi.gen.eos_reached} | {fi.gen.text!r}",
                flush=True,
            )
    if not results:
        raise RuntimeError("No frames were processed")

    rates_id = injection_pass_rates([r.res_id for r in results])
    rates_str = injection_pass_rates([r.res_str for r in results])
    max_abs = max(r.res_str.max_abs_m for r in results)
    median_ade = statistics.median(max(r.res_str.drift["ade_p"], r.res_str.drift["ade_w"]) for r in results)
    ms = statistics.mean(r.ms_generate + r.ms_teacher_force for r in results)
    out_path = write_frames(rows, p0["results_dir"], run_id)
    summary = summary_row_injection(
        run_id=run_id, seed=seed, dtype=dtype, rates_id=rates_id, rates_string=rates_str,
        median_ade=median_ade, max_abs_m=max_abs, ms_per_frame=ms,
        n_truncated=sum(not r.gen.eos_reached for r in results),
        n_roundtrip_mismatch=sum(not r.roundtrip_ids_equal for r in results),
        csv_path=p0["log_csv"], git_commit=git_commit, git_dirty=is_git_dirty(),
        route_as=getattr(adapter, "route_as", None),
    )
    print(json.dumps({"run_id": run_id, "frames": str(out_path), "id": rates_id, "string": rates_str,
                      "max_abs_m": max_abs, "notes": summary["notes"]}, indent=2))
    return 0 if "gate=PASS" in summary["notes"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
