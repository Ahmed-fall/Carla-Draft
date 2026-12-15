"""Phase-1 grid (handoff Phase 1 item 5): models x rho x condition x mask_mode x seed.

A *cell* is (model, rho, seed): one adapter and one resumable run. Inside a cell every frame is
audited under every condition (clean or a corruption, the base input: phase1.run_phase1_frame)
and every mask mode of that model. Vanilla SimLingo has no token budget, so it runs once per seed
at rho = 1 with mask_mode "none"; the random-split stub runs at each rho with the mask modes asked.

The NOISE / FOG / DARK corruptions are the condition axis here, so they are not ops of the grid.
``long_rows`` turns one summary (cell x condition x mask_mode) into long-format rows for
grid_summary.csv: one row per metric and distance, flagged ratios blanked (handoff Section 8).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from drivesplit.causal.phase1 import CONDITIONS, CORRUPTION_OPS, MASK_MODES, check_ops, default_ops

MODELS = ("vanilla", "random_split")
MIN_RHO = 0.25  # 2x2 merges of every block (random_split.py)
DEFAULT_CONDITIONS = ("clean", "NOISE_30", "NOISE_50", "FOG_0.3", "FOG_0.7", "DARK")
GRID_FIELDS = ("grid_id", "cell_id", "model", "rho_target", "rho_llm_realized", "seed", "condition", "mask_mode",
               "n_frames", "metric", "dist", "value", "log2", "ci_low", "ci_high", "flagged", "value_raw", "n")


@dataclass(frozen=True)
class Cell:
    model: str
    rho: float
    seed: int

    @property
    def cell_id(self) -> str:
        return f"{self.model}_rho{self.rho:g}_s{self.seed}"


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v for v in value.replace(" ", "").split(",") if v]
    if isinstance(value, (int, float)):  # a one-item override, e.g. causal.grid.rhos=0.5
        return [value]
    return list(value)


def grid_cells(models: Iterable[str], rhos: Iterable[float], seeds: Iterable[int]) -> List[Cell]:
    models, rhos, seeds = _as_list(models), [float(r) for r in _as_list(rhos)], [int(s) for s in _as_list(seeds)]
    for m in models:
        if m not in MODELS:
            raise ValueError(f"unknown model {m!r}; known: {MODELS}")
    for r in rhos:
        if not MIN_RHO <= r <= 1.0:
            raise ValueError(f"rho must be in [{MIN_RHO}, 1], got {r}")
    cells: List[Cell] = []
    for m in models:
        if m == "vanilla":
            cells += [Cell(m, 1.0, s) for s in seeds]
        else:
            cells += [Cell(m, r, s) for r in rhos for s in seeds]
    return cells


def cell_mask_modes(cell: Cell, mask_modes: Iterable[str]) -> List[str]:
    if cell.model == "vanilla":
        return ["none"]
    modes = _as_list(mask_modes)
    for mm in modes:
        if mm not in MASK_MODES or mm == "none":
            raise ValueError(f"mask_mode for {cell.model} must be mask_held or mask_free, got {mm!r}")
    return modes


def check_conditions(conditions: Iterable[str]) -> List[str]:
    conds = _as_list(conditions)
    for c in conds:
        if c not in CONDITIONS:
            raise ValueError(f"unknown condition {c!r}; known: {CONDITIONS}")
    return conds


def grid_ops(value: Any, donor_rule: Optional[str]) -> List[str]:
    ops = default_ops(donor_rule) if value is None else check_ops(_as_list(value), donor_rule)
    if value is not None:
        bad = [op for op in ops if op in CORRUPTION_OPS]
        if bad:
            raise ValueError(f"{bad} are grid conditions (causal.grid.conditions), not ops")
    return [op for op in ops if op not in CORRUPTION_OPS]


def _num(v: Any) -> Optional[float]:
    if v is None:
        return None
    v = float(v)
    return None if math.isnan(v) else v


def long_rows(summary: Mapping[str, Any], *, grid_id: str, cell: Cell, condition: str, mask_mode: str,
              rho_llm_realized: Optional[float]) -> List[Dict[str, Any]]:
    base = {"grid_id": grid_id, "cell_id": cell.cell_id, "model": cell.model, "rho_target": cell.rho,
            "rho_llm_realized": rho_llm_realized, "seed": cell.seed, "condition": condition,
            "mask_mode": mask_mode, "n_frames": summary.get("n_frames")}
    rows: List[Dict[str, Any]] = []

    def ratio_row(metric: str, dist: str, e: Mapping[str, Any]) -> Dict[str, Any]:
        flagged = bool(e.get("flagged"))
        ci = e.get("ci") or {}
        return {**base, "metric": metric, "dist": dist,
                "value": None if flagged else _num(e.get("value")),
                "log2": None if flagged else _num(e.get("log2")),
                "ci_low": None if flagged else _num(ci.get("low")),
                "ci_high": None if flagged else _num(ci.get("high")),
                "flagged": flagged, "value_raw": _num(e.get("value")), "n": e.get("n")}

    headline = summary.get("headline") or {}
    for key, e in headline.items():
        if isinstance(e, Mapping) and "__" in key:
            rows.append(ratio_row(*key.split("__", 1), e))
    # metrics.md C.8 (decided): rho_NEGATE per source label, with the headline denominator
    den = headline.get("denominator", "CAM_BLANK_regen")
    for lab, block in (summary.get("by_label") or {}).items():
        for key, e in block.items():
            parts = key.split("__")
            if len(parts) == 3 and parts[0] == "rho_NEGATE" and parts[2] == f"den_{den}" and isinstance(e, Mapping):
                rows.append(ratio_row("rho_NEGATE_by_label", f"{parts[1]}:{lab}", e))
    for key, e in (summary.get("follow_through") or {}).items():
        rows.append({**base, "metric": "follow_through", "dist": key, "value": e["rate"], "log2": None,
                     "ci_low": None, "ci_high": None, "flagged": False, "value_raw": e["rate"], "n": e["n"]})
    return rows
