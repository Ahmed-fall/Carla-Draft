"""Donor frames for SWAP, ES_SWAP_SPEED and ES_SWAP_TP (handoff Section 5.1).

Section 5.1 says donors come "from the same shard, never the same route/scenario as the target
frame". Each local shard holds one scenario type, so the rule has two readings (metrics.md C.1).
Both are implemented and the run must name one; there is no default:

* ``same_shard_other_route``: same scenario type (shard), different route. A route directory is
  one scenario instance (e.g. ``Town01_..._Scenario8_4_route0_...``), so "route/scenario" is
  read as that instance.
* ``other_shard``: a different scenario type.

Per-op constraints: SWAP needs a donor whose commentary has a different decision label (labels
from :mod:`labels`, not M6's column); ES_SWAP_SPEED needs |dv| >= 3 m/s; ES_SWAP_TP has none.
The draw is ``numpy.random.default_rng([seed, crc32(target frame_id), salt])`` over the eligible
donors sorted by frame_id, so it is deterministic and does not depend on pool order.
"""

from __future__ import annotations

import zlib
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from drivesplit.causal import labels as L
from drivesplit.causal.ego import MIN_SPEED_GAP_MPS, speed_gap_ok
from drivesplit.causal.text import NotApplicable

DONOR_RULES = ("same_shard_other_route", "other_shard")
DONOR_OPS = ("SWAP", "ES_SWAP_SPEED", "ES_SWAP_TP")
_SALT = {"SWAP": 101, "ES_SWAP_SPEED": 102, "ES_SWAP_TP": 103}


class NoDonor(NotApplicable):
    """No eligible donor for this frame and op (the frame is logged as skipped)."""


def check_rule(rule: Optional[str]) -> str:
    if rule not in DONOR_RULES:
        raise ValueError(
            f"causal.phase1.donor_rule must be one of {DONOR_RULES} (metrics.md C.1), got {rule!r}")
    return rule


class DonorPool:
    def __init__(self, records: Sequence[Any], lexicon: L.Lexicon):
        self._records = sorted(records, key=lambda r: r.frame_id)
        self._labels: Dict[str, str] = {r.frame_id: L.longitudinal_label(r.commentary, lexicon) for r in self._records}

    def __len__(self) -> int:
        return len(self._records)

    def label_of(self, record: Any) -> str:
        return self._labels[record.frame_id]

    def candidates(self, target: Any, rule: str) -> List[Any]:
        check_rule(rule)
        if rule == "same_shard_other_route":
            return [r for r in self._records if r.scenario == target.scenario and r.route != target.route]
        return [r for r in self._records if r.scenario != target.scenario]

    def pick(self, op: str, target: Any, rule: str, *, target_label: str, seed: int) -> Any:
        if op not in DONOR_OPS:
            raise ValueError(f"no donor needed for {op}")
        cands = self.candidates(target, rule)
        if op == "SWAP":
            if target_label not in L.LONGITUDINAL_LABELS:
                raise NoDonor(f"target has no decision label ({target_label})")
            cands = [r for r in cands if self._labels[r.frame_id] not in (target_label, L.UNKNOWN)]
        elif op == "ES_SWAP_SPEED":
            cands = [r for r in cands if speed_gap_ok(target.speed, r.speed)]
        if not cands:
            extra = f" with |dv| >= {MIN_SPEED_GAP_MPS:g} m/s" if op == "ES_SWAP_SPEED" else ""
            raise NoDonor(f"no {op} donor under rule {rule}{extra} for {target.frame_id}")
        rng = np.random.default_rng([int(seed), zlib.crc32(target.frame_id.encode("utf-8")), _SALT[op]])
        return cands[int(rng.integers(len(cands)))]
