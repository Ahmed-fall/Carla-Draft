"""Unit tests for DriveSPLITCarlaAgent (CARLA-free mock test) and multi-route telemetry aggregation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import pytest

from drivesplit.carla.latency_wrapper import ControlCommand
from drivesplit.carla.simlingo_agent_adapter import DriveSPLITCarlaAgent, get_entry_point
from scripts.run_carla_eval import aggregate_telemetry_dir, resolve_carla_pythonpaths


class _MockSimLingoAgent:
    """Minimal CARLA-free stand-in for `RenzKa/simlingo`'s `LingoAgent`."""

    track = "SENSORS"

    def __init__(self, carla_host: str, carla_port: int, debug: bool) -> None:
        self.carla_host = carla_host
        self.carla_port = carla_port
        self.debug = debug
        self.setup_ckpt: str | None = None
        self.global_plan = None
        self.destroyed = False

    def setup(self, path_to_conf_file: str) -> None:
        self.setup_ckpt = path_to_conf_file

    def sensors(self) -> List[Dict[str, Any]]:
        return [{"type": "sensor.camera.rgb", "id": "rgb_front"}]

    def set_global_plan(self, gps: Any, world: Any) -> None:
        self.global_plan = (gps, world)

    def run_step(self, input_data: Any, timestamp: float) -> ControlCommand:
        return ControlCommand(throttle=0.4, steer=0.0, brake=0.0)

    def destroy(self) -> None:
        self.destroyed = True


def test_carla_adapter_entry_point_and_per_route_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert get_entry_point() == "DriveSPLITCarlaAgent"

    telemetry_dir = tmp_path / "telemetry"
    monkeypatch.setenv("DRIVESPLIT_TELEMETRY_DIR", str(telemetry_dir))
    monkeypatch.setenv("DRIVESPLIT_OVERRIDES", "carla.eval_mode=latency_injected,carla.latency_wrapper.synthetic_delay_ms=100")

    agent = DriveSPLITCarlaAgent(base_agent_factory=_MockSimLingoAgent)
    agent.setup("config.yaml")
    assert agent.track == "SENSORS"
    assert len(agent.sensors()) == 1

    agent.set_global_plan([("gps0", 1)], [("world0", 1)])
    assert agent.base_agent.global_plan is not None

    # Simulate 2 consecutive routes; destroy() must save distinct route_000 and route_001 files
    for _route in range(2):
        for tick, spd in enumerate([10.0, 9.5, 8.5, 7.0, 5.0]):
            cmd = agent.run_step({"speed": spd}, tick * 0.05)
            assert hasattr(cmd, "throttle")
        agent.destroy()

    files = sorted(telemetry_dir.glob("route_*_telemetry.json"))
    assert len(files) == 2

    mean_ms, mean_jerk = aggregate_telemetry_dir(telemetry_dir, dt_s=0.05)
    assert mean_ms is not None and mean_ms > 0.0
    assert mean_jerk is not None and mean_jerk > 0.0


def test_resolve_carla_pythonpaths_discovers_egg(tmp_path: Path) -> None:
    dist_dir = tmp_path / "PythonAPI" / "carla" / "dist"
    dist_dir.mkdir(parents=True)
    egg = dist_dir / "carla-0.9.15-py3.10-linux-x86_64.egg"
    egg.write_text("", encoding="utf-8")

    paths = resolve_carla_pythonpaths(tmp_path)
    assert str(egg) in paths
