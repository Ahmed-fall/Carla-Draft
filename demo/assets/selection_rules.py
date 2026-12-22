from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

# Common CARLA/SimLingo command IDs. Configurable; validation reports actual coverage.
DEFAULT_REQUIRED_COMMANDS = [1, 2, 3, 4, 5, 6]
COMMAND_NAMES = {
    1: "LEFT",
    2: "RIGHT",
    3: "STRAIGHT",
    4: "LANEFOLLOW",
    5: "CHANGELANELEFT",
    6: "CHANGELANERIGHT",
}


@dataclass
class SelectionConfig:
    seed: int = 42
    target_count: int = 40
    min_stopped: int = 3
    max_stopped: int = 4
    stopped_speed_mps: float = 0.1
    required_commands: list[int] = field(default_factory=lambda: list(DEFAULT_REQUIRED_COMMANDS))
    # Scenarios are data-driven: all scenarios present in the combined candidate pool are required
    # unless explicitly overridden.
    required_scenarios: list[str] | None = None
    require_hazard_examples: bool = True
    min_hazard: int = 1
    require_m6_junction: bool = True
    min_m6_junction: int = 1


def _as_int(value: Any, default: int = -1) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _norm_str(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    s = _norm_str(value).lower()
    return s in {"1", "true", "yes", "y"}


def normalize_candidate(row: dict[str, Any], source_dataset: str, source_csv: str, row_index: int) -> dict[str, Any]:
    scenario = _norm_str(row.get("scenario") or row.get("scenario_type") or row.get("town_scenario") or "unknown")
    route = _norm_str(row.get("route") or row.get("route_id") or row.get("route_dir") or "unknown")
    frame = _as_int(row.get("frame") or row.get("frame_id") or row.get("frame_idx"), -1)
    command = _as_int(row.get("command") or row.get("command_near") or row.get("cmd"), -1)
    speed = _as_float(row.get("speed") or row.get("speed_mps") or row.get("ego_speed"), 0.0)
    rgb_path = _norm_str(row.get("rgb_path") or row.get("image_path") or row.get("rgb") or "")
    # Prefer explicit sample_id (M6) or construct stable composite id.
    sample_id = _norm_str(row.get("sample_id") or "")
    raw_frame_id = _norm_str(row.get("frame_id"))
    if sample_id:
        frame_id = f"{source_dataset}/{sample_id}"
    elif raw_frame_id and "/" in raw_frame_id:
        frame_id = raw_frame_id
    else:
        frame_id = f"{source_dataset}/{scenario}/{route}/{frame:04d}" if frame >= 0 else f"{source_dataset}/{scenario}/{route}/row{row_index:04d}"

    hazard_tags: list[str] = []
    # Data-driven hazard flags; keep conservative and explicit.
    for key in ("hazard", "is_hazard", "has_hazard", "hazard_type"):
        val = row.get(key)
        if isinstance(val, str) and val.strip() and val.strip().lower() not in {"0", "false", "none", "nan", "no", ""}:
            hazard_tags.append(f"{key}:{val.strip()}")
        elif isinstance(val, (int, float)) and val:
            hazard_tags.append(f"{key}:{val}")
    scenario_l = scenario.lower()
    for token in ("hazard", "collision", "pedestrian", "adversarial", "dynamic", "crossing"):
        if token in scenario_l and f"scenario:{token}" not in hazard_tags:
            hazard_tags.append(f"scenario:{token}")

    decision_lon = _norm_str(row.get("decision_lon") or "")
    decision_lat = _norm_str(row.get("decision_lat") or "")
    is_junction = any(t in scenario_l for t in ("junction", "intersection", "turn")) or _as_bool(row.get("junction")) or _as_bool(row.get("is_junction"))
    is_right_turn = command == 2 or "right" in decision_lat.lower() or "right" in scenario_l

    return {
        "frame_id": frame_id,
        "sample_id": sample_id or None,
        "source_dataset": source_dataset,
        "source_csv": source_csv,
        "source_row_index": row_index,
        "source_shard": _norm_str(row.get("source_shard") or "") or None,
        "scenario": scenario,
        "route": route,
        "frame": frame,
        "command": command,
        "command_name": COMMAND_NAMES.get(command, str(command)),
        "speed_mps": speed,
        "is_stopped": False,  # recomputed with config
        "decision_lon": decision_lon,
        "decision_lat": decision_lat,
        "rgb_path": rgb_path,
        "image_path": _norm_str(row.get("image_path") or "") or None,
        "measurements_member_path": _norm_str(row.get("measurements_path") or row.get("metadata_path") or ""),
        "commentary_member_path": _norm_str(row.get("commentary_path") or ""),
        "hazard_tags": hazard_tags,
        "is_hazard": bool(hazard_tags),
        "is_junction": is_junction,
        "is_right_turn": is_right_turn,
        "selection_reason": [],
        "_row": dict(row),
    }


def load_candidates(rows: list[dict[str, Any]], source_dataset: str, source_csv: str) -> list[dict[str, Any]]:
    return [normalize_candidate(r, source_dataset, source_csv, i) for i, r in enumerate(rows)]


def _mark_stopped(candidates: list[dict[str, Any]], config: SelectionConfig) -> None:
    for c in candidates:
        c["is_stopped"] = float(c.get("speed_mps", 0.0)) <= config.stopped_speed_mps


def _unique_by_frame_id(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out = []
    for c in candidates:
        fid = c["frame_id"]
        if fid in seen:
            continue
        seen.add(fid)
        out.append(c)
    return out


def _pick_one(pool: list[dict[str, Any]], rng: random.Random, used: set[str], reason: str) -> dict[str, Any] | None:
    choices = [c for c in pool if c["frame_id"] not in used]
    if not choices:
        return None
    # Deterministic: shuffle copy with rng then pick first.
    choices = list(choices)
    rng.shuffle(choices)
    chosen = choices[0]
    chosen.setdefault("selection_reason", []).append(reason)
    used.add(chosen["frame_id"])
    return chosen


def select_curated_frames(
    phase0_rows: list[dict[str, Any]],
    m6_rows: list[dict[str, Any]],
    config: SelectionConfig | None = None,
    *,
    phase0_csv: str = "data/simlingo_index/phase0_sample_1000.csv",
    m6_csv: str = "data/index/m6/m6_junction_500.csv",
    m6_extra_rows: list[dict[str, Any]] | None = None,
    m6_extra_csv: str = "data/index/m6/manifest_10000.csv",
) -> list[dict[str, Any]]:
    cfg = config or SelectionConfig()
    rng = random.Random(cfg.seed)

    phase0 = load_candidates(phase0_rows, "phase0", phase0_csv)
    m6 = load_candidates(m6_rows, "m6", m6_csv)
    if m6_extra_rows:
        m6_extra = load_candidates(m6_extra_rows, "m6", m6_extra_csv)
        m6 = m6 + m6_extra
    _mark_stopped(phase0, cfg)
    _mark_stopped(m6, cfg)

    all_candidates = _unique_by_frame_id(phase0 + m6)
    by_id = {c["frame_id"]: c for c in all_candidates}
    used: set[str] = set()
    selected: list[dict[str, Any]] = []

    def add(candidate: dict[str, Any] | None) -> None:
        if candidate is None:
            return
        # keep reference from by_id so reasons accumulate
        selected.append(by_id[candidate["frame_id"]])

    # 1) Required command coverage across combined pool.
    for cmd in cfg.required_commands:
        pool = [c for c in all_candidates if c["command"] == cmd]
        add(_pick_one(pool, rng, used, f"required_command:{cmd}"))

    # 2) Required scenarios (data-driven by default).
    required_scenarios = cfg.required_scenarios
    if required_scenarios is None:
        required_scenarios = sorted({c["scenario"] for c in all_candidates if c["scenario"]})
    for scenario in required_scenarios:
        if any(c["scenario"] == scenario for c in selected):
            continue
        pool = [c for c in all_candidates if c["scenario"] == scenario]
        add(_pick_one(pool, rng, used, f"required_scenario:{scenario}"))

    # 3) Stopped frames (3-4).
    stopped_pool = [c for c in all_candidates if c["is_stopped"]]
    stopped_needed = cfg.min_stopped - sum(1 for c in selected if c["is_stopped"])
    for _ in range(max(0, stopped_needed)):
        add(_pick_one(stopped_pool, rng, used, "stopped_frame"))

    # 4) Hazard examples.
    hazard_pool = [c for c in all_candidates if c["is_hazard"]]
    hazard_needed = cfg.min_hazard - sum(1 for c in selected if c["is_hazard"])
    for _ in range(max(0, hazard_needed)):
        add(_pick_one(hazard_pool, rng, used, "hazard_example"))

    # 5) M6 junction / right-turn coverage (Phase0 has no right-turn examples).
    m6_junction_pool = [c for c in m6 if c["is_junction"] or c["is_right_turn"] or c["command"] == 2]
    m6_needed = cfg.min_m6_junction - sum(1 for c in selected if c["source_dataset"] == "m6" and (c["is_junction"] or c["is_right_turn"] or c["command"] == 2))
    for _ in range(max(0, m6_needed)):
        add(_pick_one(m6_junction_pool, rng, used, "m6_junction_right_turn"))

    # 6) Fill remaining slots deterministically, preferring diversity.
    remaining = [c for c in all_candidates if c["frame_id"] not in used]
    rng.shuffle(remaining)

    def diversity_key(c: dict[str, Any]) -> tuple:
        # Prefer underrepresented commands/scenarios/sources.
        cmd_count = sum(1 for s in selected if s["command"] == c["command"])
        scen_count = sum(1 for s in selected if s["scenario"] == c["scenario"])
        src_count = sum(1 for s in selected if s["source_dataset"] == c["source_dataset"])
        stopped_count = sum(1 for s in selected if s["is_stopped"])
        hazard_count = sum(1 for s in selected if s["is_hazard"])
        # avoid exceeding stopped max unless necessary
        stopped_penalty = 1 if (c["is_stopped"] and stopped_count >= cfg.max_stopped) else 0
        return (stopped_penalty, cmd_count, scen_count, src_count, hazard_count)

    while len(selected) < cfg.target_count and remaining:
        remaining.sort(key=diversity_key)
        chosen = remaining.pop(0)
        chosen.setdefault("selection_reason", []).append("fill_diversity")
        used.add(chosen["frame_id"])
        selected.append(chosen)

    # 7) If over-selected (can happen if required scenarios > target), trim deterministically
    # while preserving mandatory constraints.
    if len(selected) > cfg.target_count:
        selected = _trim_to_target(selected, cfg, rng)

    # Stable output ordering for reproducibility.
    selected.sort(key=lambda c: (c["source_dataset"], c["scenario"], c["route"], int(c["frame"]) if c["frame"] >= 0 else 10**9, c["frame_id"]))
    # remove internal row payload from manifest
    for c in selected:
        c.pop("_row", None)
    return selected


def _trim_to_target(selected: list[dict[str, Any]], cfg: SelectionConfig, rng: random.Random) -> list[dict[str, Any]]:
    # Keep mandatory picks; drop lowest-priority extras.
    must_keep: set[str] = set()
    # keep one per required command
    for cmd in cfg.required_commands:
        for c in selected:
            if c["command"] == cmd:
                must_keep.add(c["frame_id"])
                break
    # keep required scenarios
    required_scenarios = cfg.required_scenarios or sorted({c["scenario"] for c in selected})
    for scenario in required_scenarios:
        for c in selected:
            if c["scenario"] == scenario:
                must_keep.add(c["frame_id"])
                break
    # keep minimum stopped
    stopped = [c for c in selected if c["is_stopped"]]
    rng.shuffle(stopped)
    for c in stopped[: cfg.min_stopped]:
        must_keep.add(c["frame_id"])
    # keep minimum hazard
    hazards = [c for c in selected if c["is_hazard"]]
    rng.shuffle(hazards)
    for c in hazards[: cfg.min_hazard]:
        must_keep.add(c["frame_id"])
    # keep m6 junction/right-turn
    m6j = [c for c in selected if c["source_dataset"] == "m6" and (c["is_junction"] or c["is_right_turn"] or c["command"] == 2)]
    rng.shuffle(m6j)
    for c in m6j[: cfg.min_m6_junction]:
        must_keep.add(c["frame_id"])

    optional = [c for c in selected if c["frame_id"] not in must_keep]
    rng.shuffle(optional)
    kept = [c for c in selected if c["frame_id"] in must_keep]
    for c in optional:
        if len(kept) >= cfg.target_count:
            break
        kept.append(c)
    # If mandatory itself exceeds target, fail loudly.
    if len(kept) > cfg.target_count:
        raise ValueError(
            f"Selection constraints require {len(kept)} frames but target_count={cfg.target_count}. "
            "Relax constraints or increase target_count."
        )
    return kept


def validate_selection(frames: list[dict[str, Any]], config: SelectionConfig | None = None) -> dict[str, Any]:
    cfg = config or SelectionConfig()
    errors: list[str] = []
    warnings: list[str] = []

    ids = [c["frame_id"] for c in frames]
    if len(ids) != len(set(ids)):
        errors.append("duplicate frame_id detected")
    if len(frames) != cfg.target_count:
        errors.append(f"expected {cfg.target_count} frames, got {len(frames)}")

    present_commands = sorted({int(c["command"]) for c in frames})
    missing_commands = [c for c in cfg.required_commands if c not in present_commands]
    if missing_commands:
        errors.append(f"missing required commands: {missing_commands}")

    required_scenarios = cfg.required_scenarios or []
    if required_scenarios:
        present_scenarios = {c["scenario"] for c in frames}
        missing_scenarios = [s for s in required_scenarios if s not in present_scenarios]
        if missing_scenarios:
            errors.append(f"missing required scenarios: {missing_scenarios}")

    stopped = [c for c in frames if c.get("is_stopped")]
    if not (cfg.min_stopped <= len(stopped) <= cfg.max_stopped):
        errors.append(f"stopped frame count {len(stopped)} not in [{cfg.min_stopped}, {cfg.max_stopped}]")

    hazards = [c for c in frames if c.get("is_hazard")]
    if cfg.require_hazard_examples and len(hazards) < cfg.min_hazard:
        errors.append(f"hazard examples required >= {cfg.min_hazard}, got {len(hazards)}")

    m6_junction = [c for c in frames if c.get("source_dataset") == "m6" and (c.get("is_junction") or c.get("is_right_turn") or c.get("command") == 2)]
    if cfg.require_m6_junction and len(m6_junction) < cfg.min_m6_junction:
        errors.append(f"missing M6 junction/right-turn coverage (need >= {cfg.min_m6_junction})")

    # Phase0 has no right-turn examples (issue note) - ensure we didn't rely on phase0 for right turn.
    phase0_right = [c for c in frames if c.get("source_dataset") == "phase0" and c.get("command") == 2]
    if phase0_right:
        warnings.append("phase0 right-turn frames selected; issue states phase0 has no right-turn examples - verify data")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "counts": {
            "total": len(frames),
            "stopped": len(stopped),
            "hazard": len(hazards),
            "m6_junction_right_turn": len(m6_junction),
        },
        "present_commands": present_commands,
        "missing_commands": missing_commands,
        "present_scenarios": sorted({c.get("scenario", "") for c in frames}),
    }
