"""Bench2Drive / CARLA Leaderboard Agent Entry Point for DriveSPLIT (Member 1).

Bridges `RenzKa/simlingo`'s `LingoAgent` with:
  1. Unified `config.yaml` vision module swapping (`vision.method`, `vision.rho`)
     via Integration Rule 1 (`drivesplit.registry.build_vision_module`).
  2. `LatencyInjectedAgent` wrapper when `carla.eval_mode == "latency_injected"`
     or `carla.latency_wrapper.enabled == true`.

Pass this file as `--agent drivesplit/carla/simlingo_agent_adapter.py` and
`--agent-config config.yaml` to Bench2Drive's `leaderboard_evaluator.py`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from drivesplit.carla.latency_wrapper import LatencyInjectedAgent
from drivesplit.config import load_config
from drivesplit.registry import build_vision_module
from drivesplit.utils.seeding import seed_everything


def get_entry_point() -> str:
    """CARLA Leaderboard / Bench2Drive agent discovery hook."""
    return "DriveSPLITCarlaAgent"


def _resolve_simlingo_agent_cls(simlingo_root: Path) -> Any:
    """Import `LingoAgent` from the cloned `RenzKa/simlingo` repository."""
    candidate_paths = [
        simlingo_root,
        simlingo_root / "team_code",
        simlingo_root / "leaderboard" / "team_code",
    ]
    for p in candidate_paths:
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    try:
        from agent_simlingo import LingoAgent  # type: ignore

        return LingoAgent
    except ImportError as exc:
        raise ImportError(
            f"Could not import LingoAgent from SimLingo at '{simlingo_root}'. "
            "Run `bash scripts/setup_carla_bench2drive.sh` and set SIMLINGO_ROOT."
        ) from exc


class DriveSPLITCarlaAgent:
    """CARLA Leaderboard `AutonomousAgent`-compatible wrapper around SimLingo + DriveSPLIT."""

    def __init__(self, carla_host: str = "127.0.0.1", carla_port: int = 2000, debug: bool = False) -> None:
        self.carla_host = carla_host
        self.carla_port = carla_port
        self.debug = debug
        self.cfg: Dict[str, Any] = {}
        self.vision_module: Optional[Any] = None
        self.base_agent: Optional[Any] = None
        self.wrapped_agent: Optional[LatencyInjectedAgent] = None

    def setup(self, path_to_conf_file: str) -> None:
        """Load unified `config.yaml`, attach vision module, and initialize latency wrapper."""
        override_env = os.environ.get("DRIVESPLIT_OVERRIDES", "").strip()
        overrides = [x for x in override_env.split(",") if x] if override_env else None
        self.cfg = load_config(path_to_conf_file, overrides=overrides)

        seed = int(self.cfg.get("experiment", {}).get("default_seed", 42))
        seed_everything(seed)

        # Build the configured vision module via Integration Rule 1
        self.vision_module = build_vision_module(self.cfg)

        simlingo_root = Path(self.cfg["paths"]["simlingo_root"]).resolve()
        lingo_cls = _resolve_simlingo_agent_cls(simlingo_root)
        self.base_agent = lingo_cls(self.carla_host, self.carla_port, self.debug)

        simlingo_ckpt = str(self.cfg["paths"]["simlingo_checkpoint"])
        self.base_agent.setup(simlingo_ckpt)

        # Attach DriveSPLIT vision module + budget onto the underlying SimLingo agent
        # when using non-vanilla compression (M2/M3/M4).
        vision_method = str(self.cfg["vision"]["method"]).lower()
        if vision_method != "vanilla":
            setattr(self.base_agent, "drivesplit_vision_module", self.vision_module)
            setattr(self.base_agent, "drivesplit_rho", float(self.cfg["vision"]["rho"]))
            setattr(
                self.base_agent,
                "drivesplit_use_area_log_bias",
                bool(self.cfg["vision"].get("use_area_log_bias", False)),
            )

        carla_cfg = self.cfg.get("carla", {})
        lw_cfg = carla_cfg.get("latency_wrapper", {})
        latency_enabled = bool(
            lw_cfg.get("enabled", False) or carla_cfg.get("eval_mode") == "latency_injected"
        )
        self.wrapped_agent = LatencyInjectedAgent(
            self.base_agent,
            tick_ms=float(carla_cfg.get("tick_ms", 50.0)),
            enabled=latency_enabled,
            delay_mode=str(lw_cfg.get("delay_mode", "fifo")),
            cuda_sync=bool(lw_cfg.get("cuda_sync", True)),
            synthetic_delay_ms=lw_cfg.get("synthetic_delay_ms"),
            warmup_ticks=int(lw_cfg.get("warmup_ticks", 0)),
        )

    def sensors(self) -> List[Dict[str, Any]]:
        if self.wrapped_agent is None:
            return []
        return self.wrapped_agent.sensors()

    def set_global_plan(self, *args: Any, **kwargs: Any) -> Any:
        if self.wrapped_agent is not None:
            return self.wrapped_agent.set_global_plan(*args, **kwargs)
        return None

    def run_step(self, input_data: Any, timestamp: float) -> Any:
        if self.wrapped_agent is None:
            raise RuntimeError("DriveSPLITCarlaAgent.setup() must be called before run_step().")
        return self.wrapped_agent.run_step(input_data, timestamp)

    def destroy(self, results: Optional[Any] = None) -> None:
        if self.wrapped_agent is None:
            return
        telemetry_out = os.environ.get("DRIVESPLIT_TELEMETRY_OUT")
        if telemetry_out:
            self.wrapped_agent.save_telemetry(telemetry_out)
        self.wrapped_agent.destroy()
