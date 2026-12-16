"""Setup checks A-C: verify the SimLingo fork is configured for the command audit."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from drivesplit.causal.adapters.simlingo_adapter import (
    build_query,
    command_prompt,
    load_conv_template_fn,
)
from drivesplit.causal.adapters.simlingo_paths import REPO_ROOT, simlingo_root as _resolve_root

# Oracle: agent_simlingo.py L488-528 (LMDRIVE_AUGM off, last_command carry-over not modelled).
_PHRASE = {
    1: "go left at the next intersection",
    2: "go right at the next intersection",
    3: "go straight at the next intersection",
    4: "follow the road",
    5: "do a lane change to the left",
    6: "do a lane change to the right",
}


def _expected(cmd: int, nxt: int) -> Callable[[Sequence[float]], str]:
    def build(tp: Sequence[float]) -> str:
        dist = int(math.hypot(float(tp[0]), float(tp[1])))
        then = f" then {_PHRASE[nxt]}" if _PHRASE[nxt] != _PHRASE[cmd] else ""
        if cmd == 4:
            return f"Command: {_PHRASE[cmd]}{then}."
        return f"Command: {_PHRASE[cmd]} in {dist} meter{then}."

    return build


EXPECTED_COMMANDS: Dict[Tuple[int, int], Callable[[Sequence[float]], str]] = {
    (c, n): _expected(c, n) for c in range(1, 7) for n in range(1, 7)
}
# arbitrary probe inputs (as are speed 10.0 and num_image_tokens=4 below); they do not affect outcomes
_A3_POINTS = [(23.4, -3.0), (8.0, 0.0), (0.5, 0.5)]
_FORBIDDEN_TAGS = ("<SAFETY>", "<INSTRUCTION_FOLLOWING>")
_MISSING = object()


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str


def _load_yaml(path: Path) -> Any:
    from omegaconf import OmegaConf

    return OmegaConf.to_container(OmegaConf.load(str(path)), resolve=False)


def _get(cfg: Any, dotted: str) -> Any:
    cur = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return _MISSING
        cur = cur[part]
    return cur


def _hydra_check(cfg: Any, name: str, key: str, expected: Any, what: str) -> CheckResult:
    val = _get(cfg, key)
    if val is _MISSING:
        return CheckResult(name, False, f"{what}: key '{key}' missing from hydra config")
    leaf = key.rsplit(".", 1)[-1]
    # bool is an int subclass: compare type too so hist_len=True / use_global_img=0 do not pass
    ok = val == expected and type(val) is type(expected)
    return CheckResult(name, ok, f"{leaf} = {val!r} (expected {expected!r})")


def run_checks(
    hydra_config: Path,
    simlingo_root: Optional[Path] = None,
    *,
    get_conv_template: Optional[Callable[[str], Any]] = None,
) -> List[CheckResult]:
    root = _resolve_root(simlingo_root)
    cfg = _load_yaml(Path(hydra_config))
    out: List[CheckResult] = []

    # A1 (informational)
    cfg_py = root / "team_code" / "config_simlingo.py"
    m = re.search(r"self\.eval_route_as\s*=\s*(['\"][^'\"]*['\"]|-?\d+)", cfg_py.read_text(encoding="utf-8"))
    out.append(CheckResult("A1", True, f"config_simlingo.py default eval_route_as = {m.group(1) if m else 'NOT FOUND'} "
                                       "(informational; expected 'target_point')"))
    # A2
    out.append(_hydra_check(cfg, "A2", "data_module.base_dataset.route_as", "target_point_command", "route_as"))

    # A3
    bad: List[str] = []
    for (c, n), exp in EXPECTED_COMMANDS.items():
        for tp in _A3_POINTS:
            try:
                got = command_prompt(c, n, tp)
            except Exception as e:  # noqa: BLE001
                got = f"<{type(e).__name__}: {e}>"
            if got != exp(tp):
                bad.append(f"({c},{n},{tp}): got {got!r}, expected {exp(tp)!r}")
    out.append(CheckResult("A3", not bad, f"{len(EXPECTED_COMMANDS) * len(_A3_POINTS)} cases vs agent rule" if not bad
                           else f"{len(bad)} mismatches; first: {bad[0]}"))
    # A4 (informational)
    out.append(CheckResult("A4", True, "agent last_command carry-over (agent_simlingo.py L516-518: last_command in 1-3 and "
                                       "far_command == 4 still shows the turn command) is not modelled by command_prompt"))

    # B1
    agent_src = (root / "team_code" / "agent_simlingo.py").read_text(encoding="utf-8")
    missing = [a for a in ("user_flag", "custom_prompt") if not re.search(rf"self\.{a}\s*=\s*None\b", agent_src)]
    problems = [f"agent does not initialise {a} = None" for a in missing]
    if any(not ln.lstrip().startswith("#") and "threading.Thread(target=self.input_thread" in ln
           for ln in agent_src.splitlines()):
        problems.append("input_thread is started (user_flag can be set at runtime)")
    out.append(CheckResult("B1", not problems, "user_flag and custom_prompt initialised to None; input_thread not started"
                           if not problems else "; ".join(problems)))

    # B2
    gct = get_conv_template
    if gct is None:
        conv = REPO_ROOT / "pretrained" / "InternVL2-1B" / "conversation.py"
        if not conv.is_file():
            out.append(CheckResult("B2", False, f"cannot load InternVL conversation.py: missing {conv}"))
        else:
            gct = load_conv_template_fn(conv)
    if gct is not None:
        nav = {"target_point": None, "command": command_prompt(1, 4, (23.4, -3))}
        hits = []
        for mode, n in nav.items():
            q = build_query(10.0, gct, 4, n)  # arbitrary probe speed / token count
            hits += [f"{mode}: {t}" for t in _FORBIDDEN_TAGS if t in q]
        out.append(CheckResult("B2", not hits, "M5 build_query emits no <SAFETY>/<INSTRUCTION_FOLLOWING> in target-point or command mode "
                               "(agent prefix path covered by B1)" if not hits
                               else "forbidden tags in prompt: " + "; ".join(hits)))

    # C1, C2
    out.append(_hydra_check(cfg, "C1", "data_module.base_dataset.hist_len", 1, "hist_len"))
    out.append(_hydra_check(cfg, "C2", "data_module.use_global_img", False, "use_global_img"))
    return out
