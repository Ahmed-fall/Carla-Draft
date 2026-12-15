"""Member 1: Scoped Junction Command-Switching Suite (PSR, CFR, D50).

Evaluates closed-loop command adherence before junctions on the top 4 integrated
checkpoints, either reusing CARLA-Language2Drive PCUs (if compatible with 0.9.15)
or using the capped DriveSPLIT suite:

    <= 20 junctions x 3 start distances x 2 feasible exits = 120 runs max

Computes:
  - CFR (Command Following Rate): fraction of trials exiting via the commanded branch.
  - PSR (Paired Success Rate): fraction of (junction, distance) start states where
    ALL feasible commands succeed without infractions.
  - D50: distance (m) before the junction where command following drops to 50%.
  - Commitment Gap: D50 - D_feas.

Runs 100% offline/pure-Python for spec generation & metric analysis on laptops
(no CARLA required locally); executes rollouts on the CARLA 0.9.15 workstation.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from drivesplit.interfaces import NavigationCommand

DEFAULT_DISTANCES_M: Tuple[float, ...] = (15.0, 30.0, 50.0)
DEFAULT_EXIT_PAIRS: Tuple[Tuple[NavigationCommand, NavigationCommand], ...] = (
    (NavigationCommand.LEFT, NavigationCommand.STRAIGHT),
    (NavigationCommand.RIGHT, NavigationCommand.STRAIGHT),
    (NavigationCommand.LEFT, NavigationCommand.RIGHT),
)


@dataclass(frozen=True)
class JunctionTrialSpec:
    """Single closed-loop junction command-switching rollout specification."""

    trial_id: str
    junction_id: str
    town: str
    distance_m: float
    command: int  # NavigationCommand value
    command_name: str
    paired_group_id: str  # Shared by all feasible exits at (junction_id, distance_m)
    source: str = "capped_suite"  # "l2d_pcu" | "capped_suite"


@dataclass
class JunctionTrialResult:
    """Outcome of one closed-loop junction trial."""

    trial_id: str
    junction_id: str
    distance_m: float
    command: int
    paired_group_id: str
    followed_command: bool
    no_infractions: bool
    route_completed: bool = True

    @property
    def succeeded(self) -> bool:
        return self.followed_command and self.no_infractions and self.route_completed


@dataclass
class JunctionSuiteSummary:
    """Aggregated junction command-switching metrics (Member 1 & Member 4/6)."""

    num_trials: int
    num_paired_states: int
    cfr: float  # Command Following Rate in [0, 100] %
    psr: float  # Paired Success Rate in [0, 100] %
    cfr_by_distance: Dict[float, float]  # distance_m -> CFR in [0, 1]
    psr_by_distance: Dict[float, float]  # distance_m -> PSR in [0, 1]
    d50_m: Optional[float]  # Distance where CFR crosses 50%

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def build_capped_junction_suite(
    *,
    max_junctions: int = 20,
    distances_m: Sequence[float] = DEFAULT_DISTANCES_M,
    exits_per_junction: int = 2,
    towns: Sequence[str] = ("Town01", "Town02", "Town03", "Town04", "Town05"),
    source: str = "capped_suite",
) -> List[JunctionTrialSpec]:
    """Construct the capped junction command-switching trial manifest.

    Enforces the plan cap: at most `max_junctions * len(distances_m) * exits_per_junction`
    (default 20 x 3 x 2 = 120 trials).
    """
    if max_junctions <= 0 or exits_per_junction < 2 or not distances_m:
        raise ValueError("Invalid junction suite dimensions.")

    specs: List[JunctionTrialSpec] = []
    sorted_dists = sorted(float(d) for d in distances_m)

    for j_idx in range(max_junctions):
        junction_id = f"J{j_idx:02d}"
        town = towns[j_idx % len(towns)]
        cmd_pair = DEFAULT_EXIT_PAIRS[j_idx % len(DEFAULT_EXIT_PAIRS)][:exits_per_junction]
        for dist in sorted_dists:
            group_id = f"{junction_id}_d{int(round(dist))}m"
            for cmd in cmd_pair:
                trial_id = f"{group_id}_{cmd.name.lower()}"
                specs.append(
                    JunctionTrialSpec(
                        trial_id=trial_id,
                        junction_id=junction_id,
                        town=town,
                        distance_m=dist,
                        command=int(cmd),
                        command_name=cmd.name,
                        paired_group_id=group_id,
                        source=source,
                    )
                )
    return specs


def save_junction_suite_manifest(
    specs: Sequence[JunctionTrialSpec],
    output_path: Union[str, Path],
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "num_trials": len(specs),
        "num_junctions": len({s.junction_id for s in specs}),
        "distances_m": sorted({s.distance_m for s in specs}),
        "trials": [asdict(s) for s in specs],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def estimate_d50_distance(cfr_by_distance: Dict[float, float]) -> Optional[float]:
    """Estimate D50 (m before junction where command following rate crosses 0.50).

    Expects `cfr_by_distance` mapping `distance_m -> rate in [0, 1]`.
    As distance to junction decreases (moving closer), command following drops.
    Returns piecewise-linear interpolated crossing distance, or boundary distance
    if all rates are >= 0.50 (returns min distance) or <= 0.50 (returns max distance).
    """
    if not cfr_by_distance:
        return None
    pts = sorted((float(d), float(r)) for d, r in cfr_by_distance.items())
    if len(pts) == 1:
        return pts[0][0]

    # Look for crossing from below 0.5 to >= 0.5 as distance increases
    for i in range(len(pts) - 1):
        d0, r0 = pts[i]
        d1, r1 = pts[i + 1]
        if (r0 <= 0.5 <= r1) or (r1 <= 0.5 <= r0):
            if abs(r1 - r0) < 1e-12:
                return 0.5 * (d0 + d1)
            frac = (0.5 - r0) / (r1 - r0)
            return d0 + frac * (d1 - d0)

    # All points above 0.5 -> model still follows commands at shortest tested distance
    if all(r > 0.5 for _, r in pts):
        return pts[0][0]
    # All points below 0.5 -> model already fails at longest tested distance
    return pts[-1][0]


def evaluate_junction_suite(results: Sequence[JunctionTrialResult]) -> JunctionSuiteSummary:
    """Compute CFR, Paired Success Rate (PSR), and D50 over junction trial outcomes."""
    if not results:
        raise ValueError("Junction results cannot be empty.")

    cfr_total = sum(1 for r in results if r.followed_command) / len(results)

    by_group: Dict[str, List[JunctionTrialResult]] = defaultdict(list)
    by_dist_trials: Dict[float, List[JunctionTrialResult]] = defaultdict(list)
    by_dist_groups: Dict[float, Dict[str, List[JunctionTrialResult]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for res in results:
        by_group[res.paired_group_id].append(res)
        by_dist_trials[res.distance_m].append(res)
        by_dist_groups[res.distance_m][res.paired_group_id].append(res)

    paired_successes = sum(
        1 for grp in by_group.values() if all(trial.succeeded for trial in grp)
    )
    psr_total = paired_successes / len(by_group)

    cfr_by_dist = {
        d: sum(1 for r in trials if r.followed_command) / len(trials)
        for d, trials in sorted(by_dist_trials.items())
    }
    psr_by_dist = {
        d: sum(1 for grp in grps.values() if all(t.succeeded for t in grp)) / len(grps)
        for d, grps in sorted(by_dist_groups.items())
    }
    d50 = estimate_d50_distance(cfr_by_dist)

    return JunctionSuiteSummary(
        num_trials=len(results),
        num_paired_states=len(by_group),
        cfr=cfr_total * 100.0,
        psr=psr_total * 100.0,
        cfr_by_distance=cfr_by_dist,
        psr_by_distance=psr_by_dist,
        d50_m=d50,
    )
