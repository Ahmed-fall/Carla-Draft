#!/usr/bin/env python3
"""Member 4 Phase 0 Gate: Run Setup Checks A-C on the SimLingo Fork.

Verifies:
  - Check A: `eval_route_as` == expected navigation prompt mode ("command")
  - Check B: `user_flag` == expected boolean (True)
  - Check C: `hist_len` == 1

Accepts a YAML/JSON SimLingo config file, or scans `third_party/simlingo`
for Hydra / Python config values when `--simlingo-config` is passed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import yaml

from drivesplit.calibration.command_audit import run_simlingo_checks_ac
from drivesplit.config import load_config


def _flatten_find(obj: Any, target_key: str) -> Any:
    if isinstance(obj, dict):
        if target_key in obj:
            return obj[target_key]
        for v in obj.values():
            found = _flatten_find(v, target_key)
            if found is not None:
                return found
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Member 4 Setup Checks A-C on SimLingo config.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--simlingo-config",
        type=Path,
        required=True,
        help="Path to SimLingo Hydra YAML or JSON config file to audit",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    exp = cfg.get("calibration", {}).get("checks_ac", {})

    raw_text = args.simlingo_config.read_text(encoding="utf-8")
    if args.simlingo_config.suffix.lower() == ".json":
        parsed = json.loads(raw_text)
    else:
        parsed = yaml.safe_load(raw_text) or {}

    extracted: Dict[str, Any] = {
        "eval_route_as": _flatten_find(parsed, "eval_route_as"),
        "user_flag": _flatten_find(parsed, "user_flag"),
        "hist_len": _flatten_find(parsed, "hist_len"),
    }
    res = run_simlingo_checks_ac(
        extracted,
        expected_eval_route_as=str(exp.get("expected_eval_route_as", "command")),
        expected_user_flag=bool(exp.get("expected_user_flag", True)),
        expected_hist_len=int(exp.get("expected_hist_len", 1)),
    )
    print(json.dumps(res.to_dict(), indent=2))
    if not res.all_passed:
        print("FAIL: One or more SimLingo Checks A-C failed.", file=sys.stderr)
        sys.exit(1)
    print("PASS: All SimLingo Setup Checks A-C verified!")


if __name__ == "__main__":
    main()
