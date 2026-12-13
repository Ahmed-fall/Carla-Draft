"""Unified configuration loader for DriveSPLIT.

Loads `config.yaml`, expands `${ENV:-default}` placeholders, and supports
dot-notation CLI overrides (e.g., `vision.method=drivesplit`, `vision.rho=0.5`).
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union

import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_val = match.group(2) if match.group(2) is not None else ""
            return os.environ.get(var_name, default_val)

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def _parse_scalar(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def apply_overrides(cfg: Dict[str, Any], overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Apply dot-separated `key.subkey=value` overrides onto a deep copy of `cfg`."""
    updated = copy.deepcopy(cfg)
    if not overrides:
        return updated

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected format 'section.key=value'.")
        key_path, raw_val = item.split("=", 1)
        keys = [k.strip() for k in key_path.split(".") if k.strip()]
        if not keys:
            raise ValueError(f"Empty key path in override '{item}'.")

        cursor: Dict[str, Any] = updated
        for key in keys[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                cursor[key] = {}
            cursor = cursor[key]
        cursor[keys[-1]] = _parse_scalar(raw_val)

    return updated


def load_config(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Load and validate the unified DriveSPLIT YAML config."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh) or {}

    cfg = _expand_env(raw_cfg)
    cfg = apply_overrides(cfg, overrides)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Dict[str, Any]) -> None:
    """Sanity-check critical project invariants from the DriveSPLIT plan."""
    vision = cfg.get("vision", {})
    rho = float(vision.get("rho", 1.0))
    if not (0.0 < rho <= 1.0):
        raise ValueError(f"vision.rho must be in (0, 1], got {rho}.")

    carla = cfg.get("carla", {})
    tick_ms = float(carla.get("tick_ms", 50.0))
    if tick_ms <= 0:
        raise ValueError(f"carla.tick_ms must be > 0, got {tick_ms}.")

    seeds = cfg.get("experiment", {}).get("seeds", [42, 43, 44])
    if not seeds:
        raise ValueError("experiment.seeds cannot be empty.")
