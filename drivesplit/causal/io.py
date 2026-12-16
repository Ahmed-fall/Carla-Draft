"""Audit outputs: per-frame parquet (handoff 5.3) and summary rows in M6's experiment_log.csv."""

from __future__ import annotations

import math

from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

# Handoff Section 5.3, in order: one row per frame x model x rho x intervention x condition x mask_mode x seed.
FRAME_FIELDS = (
    "run_id", "git_commit", "seed", "model", "rho_target", "rho_vit_realized", "rho_llm_realized",
    "n_tokens_vit", "n_tokens_llm", "intervention", "condition", "mask_mode", "commentary_mode",
    "ade_p", "fde_p", "ade_w", "fde_w", "decision_label", "follow_through", "frame_id",
    "scenario_name", "ms_per_frame",
)

INJECTION_GATE = 0.99


def frame_row(
    *,
    run_id: str, git_commit: str, seed: int, model: str, rho_target: Optional[float],
    rho_vit_realized: Optional[float], rho_llm_realized: Optional[float], n_tokens_vit: int,
    n_tokens_llm: int, intervention: str, condition: str, mask_mode: str, commentary_mode: str,
    ade_p: float, fde_p: float, ade_w: float, fde_w: float, decision_label: str,
    follow_through: Optional[bool], frame_id: str, scenario_name: str, ms_per_frame: float,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """One per-frame record with every Section 5.3 field (keyword-only, all required)."""
    values = locals()
    row = {k: values[k] for k in FRAME_FIELDS}
    for key, val in (extra or {}).items():
        if key in row:
            raise ValueError(f"extra column '{key}' would overwrite a Section 5.3 field")
        row[key] = val
    return row


def write_frames(rows: Iterable[Mapping[str, Any]], results_dir: Union[str, Path], run_id: str, *,
                 required_fields: Sequence[str] = FRAME_FIELDS) -> Path:
    """Write rows to <results_dir>/<run_id>/frames.parquet (never overwrites).

    Every column in ``required_fields`` must be present (default: the M5 frame schema, handoff
    Section 5.3); a missing one raises instead of being dropped from the file. Callers with another
    row schema (M4's offline audit) pass their own ``required_fields``.
    """
    import pandas as pd

    rows = list(rows)
    if not rows:
        raise ValueError("No rows to write")
    out = Path(results_dir) / run_id / "frames.parquet"
    if out.exists():
        raise FileExistsError(f"{out} exists; use a new run_id")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    required = list(required_fields)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"rows for {run_id} are missing required columns {missing}")
    extras = [c for c in df.columns if c not in required]
    df = df[required + extras]
    tmp = out.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out)
    return out


def _fmt_rates(r: Mapping[str, float]) -> str:
    return f"q_p={r['q_p']:.3f} q_w={r['q_w']:.3f} both={r['both']:.3f}"


def summary_row_injection(
    *,
    run_id: str, seed: int, dtype: str, rates_id: Mapping[str, float], rates_string: Mapping[str, float],
    median_ade: float, max_abs_m: float, ms_per_frame: float, n_truncated: int, n_roundtrip_mismatch: int,
    csv_path: Optional[Union[str, Path]] = None, git_commit: Optional[str] = None,
    git_dirty: Optional[bool] = None, split: str = "phase0_sample_1000", route_as: Optional[str] = None,
) -> Dict[str, str]:
    """Append the Phase-0 injection summary to M6's shared CSV via log_experiment_run.

    The gate (>= 99 % of frames pass on q_p AND q_w) is evaluated on the string-level
    re-injection, which is the one interventions use; the id-level rate is reported alongside.
    """
    from drivesplit.causal.winlock import install

    install()  # M6's logger imports fcntl (Unix only)
    from drivesplit.utils.experiment_logger import log_experiment_run

    gate = "PASS" if rates_string["both"] >= INJECTION_GATE else "FAIL"
    notes = (
        f"injection n={int(rates_id['n'])} dtype={dtype}; id {_fmt_rates(rates_id)}; "
        f"string {_fmt_rates(rates_string)}; max_abs_m={max_abs_m:.3g}; truncated={n_truncated}; "
        f"roundtrip_mismatch={n_roundtrip_mismatch}; gate={gate}"
    )
    if route_as:
        notes += f"; nav={route_as}"
    return log_experiment_run(
        run_id=run_id, member="M5", phase="phase0", method="vanilla", seed=seed, rho=1.0,
        eval_mode="offline", split=split, ms_per_frame=ms_per_frame, injection_ade=median_ade,
        notes=notes, csv_path=csv_path, git_commit=git_commit, git_dirty=git_dirty,
    )


def _r(entry: Optional[Mapping[str, Any]]) -> Optional[str]:
    if not entry or entry.get("value") is None:
        return None
    if entry.get("flagged"):  # Section 8: no ratio from a d_CAMBLANK denominator < 0.05 m
        return "flagged"
    v = float(entry["value"])
    if math.isnan(v):
        return "nan"
    ci = entry.get("ci") or {}
    if ci.get("low") is not None and ci.get("high") is not None:
        return f"{v:.3g} [{float(ci['low']):.3g},{float(ci['high']):.3g}]"
    return f"{v:.3g}"


def summary_row_phase1(
    summary: Mapping[str, Any], *, run_id: str, seed: int, ms_per_frame: float,
    csv_path: Optional[Union[str, Path]] = None, git_commit: Optional[str] = None,
    git_dirty: Optional[bool] = None, split: str = "phase0_sample_1000", rho: float = 1.0,
    condition: Optional[str] = None, mask_mode: Optional[str] = None, rho_realized: Optional[float] = None,
) -> Dict[str, str]:
    """Append one Phase-1 summary row to M6's shared CSV (headline ratios, denominator CAM_BLANK regen).

    Ratios whose median d_CAMBLANK is < 0.05 m are written as "flagged", never as numbers
    (handoff Section 8). ``shortcut_ratio`` = SR on path ADE (q_p); everything else (q_w, rho per op, MS, follow-through,
    CIs, flags) goes into ``notes``. ``injection_ade`` = median SELF residual (max of q_p, q_w ADE).
    Grid cells pass ``rho`` (target), ``condition``, ``mask_mode`` and ``rho_realized``
    (budget_error = realized - target).
    """
    from drivesplit.causal.winlock import install

    install()  # M6's logger imports fcntl (Unix only)
    from drivesplit.utils.experiment_logger import log_experiment_run

    h = summary.get("headline") or {}
    parts = [f"phase1 n={summary.get('n_frames')} dtype={summary.get('dtype')} den={h.get('denominator')}",
             f"donor_rule={summary.get('donor_rule')}"]
    if summary.get("route_as"):
        parts.append(f"nav={summary['route_as']}")
    if condition is not None or mask_mode is not None:
        parts.insert(0, f"condition={condition} mask={mask_mode}")
    budget_error = None
    if rho_realized is not None:
        parts.append(f"rho_realized={rho_realized:.3g}")
        budget_error = rho_realized - rho
    ft_rule = summary.get("follow_through_rule") or {}
    if ft_rule:
        parts.append(f"ft_rule={ft_rule.get('speed_method')}+{ft_rule.get('stopped_rule')}")
    for op in ("NEGATE", "SWAP", "DELETE"):
        p, w = _r(h.get(f"rho_{op}__ade_p")), _r(h.get(f"rho_{op}__ade_w"))
        if p or w:
            parts.append(f"rho_{op} p={p} w={w}")
    sr_p = h.get("sr__ade_p")
    if sr_p and sr_p.get("flagged"):
        parts.append(f"SR p=flagged w={_r(h.get('sr__ade_w'))}")
    elif sr_p:
        lg = math.log2(sr_p["value"]) if sr_p.get("value") and sr_p["value"] > 0 else float("nan")
        parts.append(f"SR p={_r(sr_p).split(' ')[0]} (log2 {lg:.3g}) ci={_r(sr_p)} w={_r(h.get('sr__ade_w'))}")
    if h.get("cis__ade_p") or h.get("cis__ade_w"):  # metrics.md C.11
        parts.append(f"CIS p={_r(h.get('cis__ade_p'))} w={_r(h.get('cis__ade_w'))}")
    if h.get("ms__ade_p") or h.get("ms__ade_w"):
        parts.append(f"MS p={_r(h.get('ms__ade_p'))} w={_r(h.get('ms__ade_w'))}")
    ft = summary.get("follow_through") or {}
    if "SELF/held" in ft:
        parts.append(f"follow_through SELF={ft['SELF/held']['rate']:.3g} (n={ft['SELF/held']['n']})")
    flagged = sorted(k for k, v in h.items() if isinstance(v, Mapping) and v.get("flagged"))
    if flagged:
        parts.append("flagged=" + ",".join(flagged))
    if summary.get("bootstrap"):
        parts.append(f"CI: {summary['bootstrap']['method']}")
    self_med = (summary.get("medians") or {}).get("SELF/held") or {}
    inj = max(self_med.get("ade_p", float("nan")), self_med.get("ade_w", float("nan"))) if self_med else None
    sr_val = None if not sr_p or sr_p.get("flagged") else sr_p.get("value")
    return log_experiment_run(
        run_id=run_id, member="M5", phase="phase1", method=str(summary.get("model", "vanilla")), seed=seed,
        rho=rho, eval_mode="offline", split=split, ms_per_frame=ms_per_frame, shortcut_ratio=sr_val,
        budget_error=budget_error,
        injection_ade=inj, notes="; ".join(parts), csv_path=csv_path, git_commit=git_commit, git_dirty=git_dirty,
    )
