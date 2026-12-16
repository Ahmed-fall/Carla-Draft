"""Bench2Drive / CARLA Leaderboard Agent Entry Point for DriveSPLIT (Member 1).

Bridges `RenzKa/simlingo`'s `LingoAgent` with:
  1. Unified `config.yaml` vision module swapping (`vision.method`, `vision.rho`)
     via Integration Rule 1 (`drivesplit.registry.build_vision_module`).
  2. `LatencyInjectedAgent` wrapper when `carla.eval_mode == "latency_injected"`
     or `carla.latency_wrapper.enabled == true`.
  3. Full CARLA Leaderboard / Bench2Drive `AutonomousAgent` compatibility
     (`Track.SENSORS`, `__call__`, `set_global_plan`, per-route telemetry export).

Runs 100% CARLA-free on local laptops for unit testing; automatically inherits
`leaderboard.autoagents.autonomous_agent.AutonomousAgent` on the CARLA workstation.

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

try:
    from leaderboard.autoagents.autonomous_agent import (  # type: ignore
        AutonomousAgent as _CarlaAutonomousAgent,
        Track as _CarlaTrack,
    )

    _HAS_LEADERBOARD = True
    _SENSORS_TRACK: Any = _CarlaTrack.SENSORS
except ImportError:  # pragma: no cover - local laptop without CARLA/Bench2Drive
    _HAS_LEADERBOARD = False
    _SENSORS_TRACK = "SENSORS"

    class _CarlaAutonomousAgent:  # type: ignore[no-redef]
        def __init__(self, carla_host: str = "127.0.0.1", carla_port: int = 2000, debug: bool = False) -> None:
            self.carla_host = carla_host
            self.carla_port = carla_port
            self.debug = debug
            self._global_plan = None
            self._global_plan_world_coord = None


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
            "Run `bash scripts/setup_carla_bench2drive.sh` on the workstation and set SIMLINGO_ROOT."
        ) from exc


class DriveSPLITCarlaAgent(_CarlaAutonomousAgent):
    """CARLA Leaderboard `AutonomousAgent` wrapper around SimLingo + DriveSPLIT."""

    track = _SENSORS_TRACK

    def __init__(
        self,
        carla_host: str = "127.0.0.1",
        carla_port: int = 2000,
        debug: bool = False,
        base_agent_factory: Optional[Any] = None,
    ) -> None:
        super().__init__(carla_host, carla_port, debug)
        self.carla_host = carla_host
        self.carla_port = carla_port
        self.debug = debug
        self.track = _SENSORS_TRACK
        self._base_agent_factory = base_agent_factory
        self.cfg: Dict[str, Any] = {}
        self.vision_module: Optional[Any] = None
        self.base_agent: Optional[Any] = None
        self.wrapped_agent: Optional[LatencyInjectedAgent] = None
        self._route_index: int = 0

    def setup(self, path_to_conf_file: str) -> None:
        """Load unified `config.yaml`, attach vision module, and initialize latency wrapper."""
        override_env = os.environ.get("DRIVESPLIT_OVERRIDES", "").strip()
        overrides = [x for x in override_env.split(",") if x] if override_env else None
        self.cfg = load_config(path_to_conf_file, overrides=overrides)

        seed = int(self.cfg.get("experiment", {}).get("default_seed", 42))
        seed_everything(seed)

        # Build the configured vision module via Integration Rule 1 (when PyTorch is available)
        vision_method = str(self.cfg["vision"]["method"]).lower()
        try:
            self.vision_module = build_vision_module(self.cfg)
        except RuntimeError:
            if vision_method != "vanilla":
                raise
            self.vision_module = None

        if self._base_agent_factory is not None:
            self.base_agent = self._base_agent_factory(self.carla_host, self.carla_port, self.debug)
        else:
            simlingo_root = Path(self.cfg["paths"]["simlingo_root"]).resolve()
            lingo_cls = _resolve_simlingo_agent_cls(simlingo_root)
            self.base_agent = lingo_cls(self.carla_host, self.carla_port, self.debug)

        simlingo_ckpt = str(self.cfg["paths"]["simlingo_checkpoint"])
        if hasattr(self.base_agent, "setup"):
            self.base_agent.setup(simlingo_ckpt)

        # Propagate track from underlying SimLingo agent when present
        if hasattr(self.base_agent, "track"):
            self.track = self.base_agent.track

        # Attach DriveSPLIT vision module + budget onto SimLingo without touching eval code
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

    def set_global_plan(self, global_plan_gps: Any, global_plan_world_coord: Any) -> None:
        self._global_plan = global_plan_gps
        self._global_plan_world_coord = global_plan_world_coord
        if self.wrapped_agent is not None:
            self.wrapped_agent.set_global_plan(global_plan_gps, global_plan_world_coord)

    def run_step(self, input_data: Any, timestamp: float) -> Any:
        if self.wrapped_agent is None:
            raise RuntimeError("DriveSPLITCarlaAgent.setup() must be called before run_step().")
        return self.wrapped_agent.run_step(input_data, timestamp)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if _HAS_LEADERBOARD:
            return super().__call__(*args, **kwargs)
        return self.run_step(*args, **kwargs)

    def destroy(self, results: Optional[Any] = None) -> None:
        if self.wrapped_agent is None:
            return
        telemetry_dir = os.environ.get("DRIVESPLIT_TELEMETRY_DIR")
        telemetry_out = os.environ.get("DRIVESPLIT_TELEMETRY_OUT")
        if telemetry_dir:
            out_dir = Path(telemetry_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            route_file = out_dir / f"route_{self._route_index:03d}_telemetry.json"
            self.wrapped_agent.save_telemetry(route_file)
            self._route_index += 1
        elif telemetry_out:
            self.wrapped_agent.save_telemetry(telemetry_out)
        self.wrapped_agent.reset_state()
        self.wrapped_agent.destroy()
