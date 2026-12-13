"""Unit tests for Member 1's LatencyInjectedAgent and FIFO tick-delay buffer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from drivesplit.carla.latency_wrapper import (
    ControlCommand,
    FIFOLatencyBuffer,
    LatencyInjectedAgent,
    compute_delay_ticks,
)
from drivesplit.carla.metrics import compute_comfort_metrics, compute_stopping_distance
from scripts.verify_latency_wrapper import simulate_emergency_brake


class _StepCounterAgent:
    """Returns throttle = tick / 100.0 so tests can identify exact command origin tick."""

    def __init__(self) -> None:
        self.calls = 0

    def run_step(self, input_data: Dict[str, Any], timestamp: float) -> ControlCommand:
        val = self.calls / 100.0
        self.calls += 1
        return ControlCommand(throttle=val, steer=0.0, brake=0.0)


def test_compute_delay_ticks_floor_formula() -> None:
    assert compute_delay_ticks(0.0, 50.0) == 0
    assert compute_delay_ticks(49.9, 50.0) == 0
    assert compute_delay_ticks(50.0, 50.0) == 1
    assert compute_delay_ticks(99.9, 50.0) == 1
    assert compute_delay_ticks(125.0, 50.0) == 2
    assert compute_delay_ticks(500.0, 50.0) == 10


def test_fifo_buffer_zero_delay_passthrough() -> None:
    buf = FIFOLatencyBuffer(tick_ms=50.0)
    for t in range(10):
        cmd, src = buf.push_and_pop(t, ControlCommand(throttle=t * 0.1), delay_ticks=0)
        assert cmd.throttle == pytest.approx(t * 0.1)
        assert src == t
        assert buf.queue_depth == 0


def test_fifo_buffer_constant_delay_10_ticks() -> None:
    init = ControlCommand(throttle=0.5, brake=0.0)
    buf = FIFOLatencyBuffer(tick_ms=50.0, initial_control=init)

    # Ticks 0..9 hold initial control while commands queue up
    for t in range(10):
        cmd, src = buf.push_and_pop(t, ControlCommand(throttle=0.0, brake=1.0), delay_ticks=10)
        assert cmd.throttle == pytest.approx(0.5)
        assert cmd.brake == pytest.approx(0.0)
        assert src == -1

    # Tick 10 executes command produced at tick 0
    cmd10, src10 = buf.push_and_pop(10, ControlCommand(throttle=0.0, brake=1.0), delay_ticks=10)
    assert cmd10.brake == pytest.approx(1.0)
    assert src10 == 0


def test_wrapper_disabled_matches_base_agent_exactly() -> None:
    agent = _StepCounterAgent()
    wrapper = LatencyInjectedAgent(
        agent,
        tick_ms=50.0,
        enabled=False,
        cuda_sync=False,
        synthetic_delay_ms=500.0,  # Ignored when disabled
    )
    for t in range(5):
        out = wrapper.run_step({"speed": 10.0}, t * 0.05)
        assert out.throttle == pytest.approx(t / 100.0)
        assert wrapper.telemetry[-1].delay_ticks == 0
        assert wrapper.telemetry[-1].applied_from_tick == t


def test_synthetic_500ms_delay_emergency_braking_fifo_and_blocking() -> None:
    for mode in ("fifo", "blocking"):
        t0, dist0, _ = simulate_emergency_brake(
            synthetic_delay_ms=None,
            v0_mps=15.0,
            max_decel_mps2=6.0,
            hazard_tick=20,
            delay_mode=mode,
        )
        t500, dist500, _ = simulate_emergency_brake(
            synthetic_delay_ms=500.0,
            v0_mps=15.0,
            max_decel_mps2=6.0,
            hazard_tick=20,
            delay_mode=mode,
        )
        assert t0 == 20
        assert t500 == 30  # Exact d = floor(500 / 50) = 10 ticks lag
        assert dist500 - dist0 == pytest.approx(15.0 * 0.5, abs=1e-6)


def test_telemetry_persistence_and_comfort_metrics(tmp_path: Path) -> None:
    agent = _StepCounterAgent()
    wrapper = LatencyInjectedAgent(
        agent,
        tick_ms=50.0,
        enabled=True,
        cuda_sync=False,
        synthetic_delay_ms=100.0,
    )
    speeds = [10.0, 10.0, 9.5, 8.5, 7.0, 5.0, 2.5, 0.0]
    for i, spd in enumerate(speeds):
        wrapper.run_step(
            {"speed": spd, "ego_pos_xy": (i * 0.5, 0.0), "hazard_active": i >= 2},
            i * 0.05,
        )

    summary = wrapper.get_timing_summary()
    assert summary["num_ticks"] == len(speeds)
    assert summary["max_delay_ticks"] == 2.0

    out_file = wrapper.save_telemetry(tmp_path / "telemetry.json")
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(loaded["steps"]) == len(speeds)

    comfort = compute_comfort_metrics(speeds, dt_s=0.05)
    assert comfort.max_accel_mps2 > 0.0
    assert comfort.rms_jerk_mps3 > 0.0

    stop_dist = compute_stopping_distance(wrapper.telemetry, dt_s=0.05)
    assert stop_dist is not None
    assert stop_dist == pytest.approx((len(speeds) - 1 - 2) * 0.5, abs=1e-6)
