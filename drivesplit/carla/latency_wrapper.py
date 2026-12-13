"""Latency-Injected Synchronous CARLA Agent Wrapper (Member 1).

Implements deterministic Latency-Injected Sync in CARLA synchronous mode
(delta_t = 50 ms, 20 Hz):

    d = floor(T_infer / 50 ms)

A FIFO command buffer holds the previous PID control command for `d` ticks so
that real wall-clock inference latency is physically reflected in closed-loop
driving scores, stopping distance, and comfortness.

Works seamlessly with both real `carla.VehicleControl` objects and lightweight
`ControlCommand` objects for offline/unit testing.
"""

from __future__ import annotations

import copy
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple, Union


@dataclass
class ControlCommand:
    """Lightweight CARLA-compatible vehicle control command for testing & logging."""

    throttle: float = 0.0
    steer: float = 0.0
    brake: float = 0.0
    hand_brake: bool = False
    reverse: bool = False
    manual_gear_shift: bool = False
    gear: int = 0


@dataclass
class StepTimingRecord:
    """Per-tick telemetry recorded by `LatencyInjectedAgent`."""

    tick: int
    t_infer_ms: float
    effective_delay_ms: float
    delay_ticks: int
    applied_from_tick: int
    queue_depth: int
    throttle: float
    steer: float
    brake: float
    ego_speed_mps: Optional[float] = None
    ego_pos_x: Optional[float] = None
    ego_pos_y: Optional[float] = None
    hazard_active: bool = False


def compute_delay_ticks(t_infer_ms: float, tick_ms: float = 50.0) -> int:
    """Compute integer tick delay d = floor(T_infer / tick_ms), clamped >= 0."""
    if tick_ms <= 0:
        raise ValueError(f"tick_ms must be > 0, got {tick_ms}")
    if t_infer_ms <= 0:
        return 0
    return int(math.floor(t_infer_ms / tick_ms))


def _clone_control(control: Any) -> Any:
    """Safely clone a `carla.VehicleControl` or `ControlCommand`."""
    if isinstance(control, ControlCommand):
        return copy.copy(control)
    # `carla.VehicleControl` instances are Boost.Python C++ wrappers and may not support deepcopy.
    cls = type(control)
    try:
        cloned = cls()
        for attr in (
            "throttle",
            "steer",
            "brake",
            "hand_brake",
            "reverse",
            "manual_gear_shift",
            "gear",
        ):
            if hasattr(control, attr):
                setattr(cloned, attr, getattr(control, attr))
        return cloned
    except Exception:
        return copy.copy(control)


def _default_neutral_control(template: Optional[Any] = None) -> Any:
    """Construct a neutral zero-input control matching `template` type when possible."""
    if template is not None and not isinstance(template, ControlCommand):
        try:
            ctrl = type(template)()
            ctrl.throttle = 0.0
            ctrl.steer = 0.0
            ctrl.brake = 0.0
            return ctrl
        except Exception:
            pass
    return ControlCommand(throttle=0.0, steer=0.0, brake=0.0)


def _extract_control_scalars(control: Any) -> Tuple[float, float, float]:
    return (
        float(getattr(control, "throttle", 0.0)),
        float(getattr(control, "steer", 0.0)),
        float(getattr(control, "brake", 0.0)),
    )


def _extract_ego_telemetry(input_data: Any) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Best-effort extraction of ego speed (m/s) and position (x, y) from CARLA sensor dict."""
    if not isinstance(input_data, dict):
        return None, None, None

    speed: Optional[float] = None
    pos_x: Optional[float] = None
    pos_y: Optional[float] = None

    speed_entry = input_data.get("speed") or input_data.get("SPEED")
    if isinstance(speed_entry, tuple) and len(speed_entry) >= 2:
        val = speed_entry[1]
        if isinstance(val, dict) and "speed" in val:
            speed = float(val["speed"])
        elif isinstance(val, (int, float)):
            speed = float(val)
    elif isinstance(speed_entry, (int, float)):
        speed = float(speed_entry)

    gps_entry = input_data.get("gps") or input_data.get("GPS")
    if isinstance(gps_entry, tuple) and len(gps_entry) >= 2:
        gval = gps_entry[1]
        if isinstance(gval, (list, tuple)) and len(gval) >= 2:
            pos_x, pos_y = float(gval[0]), float(gval[1])
        elif hasattr(gval, "__len__") and len(gval) >= 2:
            pos_x, pos_y = float(gval[0]), float(gval[1])

    ego_pos = input_data.get("ego_pos_xy")
    if isinstance(ego_pos, (list, tuple)) and len(ego_pos) >= 2:
        pos_x, pos_y = float(ego_pos[0]), float(ego_pos[1])

    return speed, pos_x, pos_y


class FIFOLatencyBuffer:
    """Monotonic FIFO actuation delay buffer for synchronous CARLA ticks.

    At simulation tick `t`:
      - A newly computed command `cmd` with delay `d = floor(T_infer / tick_ms)`
        becomes eligible to execute at `ready_tick = max(last_ready_tick, t + d)`.
      - All queued commands with `ready_tick <= t` are drained in FIFO order,
        updating `active_command` to the newest ready command.
      - While no newer command is ready, the buffer holds the prior PID command.
    """

    def __init__(
        self,
        tick_ms: float = 50.0,
        initial_control: Optional[Any] = None,
    ) -> None:
        if tick_ms <= 0:
            raise ValueError(f"tick_ms must be > 0, got {tick_ms}")
        self.tick_ms = float(tick_ms)
        self._queue: Deque[Tuple[int, int, Any]] = deque()
        self._active_control: Optional[Any] = (
            _clone_control(initial_control) if initial_control is not None else None
        )
        self._active_source_tick: int = -1
        self._last_ready_tick: int = -1

    def reset(self, initial_control: Optional[Any] = None) -> None:
        self._queue.clear()
        self._active_control = (
            _clone_control(initial_control) if initial_control is not None else None
        )
        self._active_source_tick = -1
        self._last_ready_tick = -1

    @property
    def queue_depth(self) -> int:
        return len(self._queue)

    def push_and_pop(
        self,
        current_tick: int,
        new_control: Optional[Any],
        delay_ticks: int,
    ) -> Tuple[Any, int]:
        """Push an optional new control scheduled at `current_tick + delay_ticks`, return active control.

        Returns:
            `(applied_control, source_tick)` where `source_tick` is the tick at which
            `applied_control` was computed (`-1` if still holding the initial neutral command).
        """
        if delay_ticks < 0:
            raise ValueError(f"delay_ticks must be >= 0, got {delay_ticks}")

        if new_control is not None:
            if self._active_control is None:
                self._active_control = _default_neutral_control(new_control)
            ready_tick = max(self._last_ready_tick, current_tick + delay_ticks)
            self._last_ready_tick = ready_tick
            self._queue.append((ready_tick, current_tick, _clone_control(new_control)))

        while self._queue and self._queue[0][0] <= current_tick:
            _, src_tick, cmd = self._queue.popleft()
            self._active_control = cmd
            self._active_source_tick = src_tick

        if self._active_control is None:
            self._active_control = ControlCommand()

        return _clone_control(self._active_control), self._active_source_tick


class LatencyInjectedAgent:
    """Wraps any CARLA `AutonomousAgent` to inject real or synthetic inference latency.

    Features:
      - Measures wall-clock inference time `T_infer` (with optional `torch.cuda.synchronize()`).
      - Computes `d = floor(T_infer / tick_ms)` for deterministic 50 ms synchronous CARLA ticks.
      - Supports `delay_mode`:
          * `"fifo"` (default): evaluates every tick, queues controls in `FIFOLatencyBuffer`
            with `d` ticks of actuation lag while holding prior PID commands.
          * `"blocking"`: single-GPU non-pipelined semantics; while an inference of `d` ticks
            is in flight, no new inference starts and the prior PID command is held.
      - Supports `synthetic_delay_ms` override (e.g., 500 ms -> d=10 ticks) for verification.
      - Records full step-level timing and control telemetry for comfort & stopping distance metrics.
    """

    def __init__(
        self,
        base_agent: Any,
        *,
        tick_ms: float = 50.0,
        enabled: bool = True,
        delay_mode: str = "fifo",
        cuda_sync: bool = True,
        synthetic_delay_ms: Optional[float] = None,
        warmup_ticks: int = 0,
        initial_control: Optional[Any] = None,
    ) -> None:
        if delay_mode not in ("fifo", "blocking"):
            raise ValueError(f"delay_mode must be 'fifo' or 'blocking', got '{delay_mode}'")
        self.base_agent = base_agent
        self.tick_ms = float(tick_ms)
        self.enabled = bool(enabled)
        self.delay_mode = delay_mode
        self.cuda_sync = bool(cuda_sync)
        self.synthetic_delay_ms = (
            float(synthetic_delay_ms) if synthetic_delay_ms is not None else None
        )
        self.warmup_ticks = int(warmup_ticks)
        self._buffer = FIFOLatencyBuffer(tick_ms=self.tick_ms, initial_control=initial_control)
        self._tick: int = 0
        self._busy_until_tick: int = 0
        self.telemetry: List[StepTimingRecord] = []

    def reset_state(self, initial_control: Optional[Any] = None) -> None:
        self._buffer.reset(initial_control=initial_control)
        self._tick = 0
        self._busy_until_tick = 0
        self.telemetry.clear()

    # Forward standard CARLA AutonomousAgent lifecycle hooks
    def setup(self, path_to_conf_file: str, *args: Any, **kwargs: Any) -> Any:
        self.reset_state()
        if hasattr(self.base_agent, "setup"):
            return self.base_agent.setup(path_to_conf_file, *args, **kwargs)
        return None

    def sensors(self) -> List[Dict[str, Any]]:
        if hasattr(self.base_agent, "sensors"):
            return self.base_agent.sensors()
        return []

    def set_global_plan(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self.base_agent, "set_global_plan"):
            return self.base_agent.set_global_plan(*args, **kwargs)
        return None

    def destroy(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self.base_agent, "destroy"):
            return self.base_agent.destroy(*args, **kwargs)
        return None

    def _maybe_cuda_sync(self) -> None:
        if not self.cuda_sync:
            return
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass

    def _run_timed_inference(self, input_data: Any, timestamp: float) -> Tuple[Any, float]:
        self._maybe_cuda_sync()
        t0 = time.perf_counter()
        control = self.base_agent.run_step(input_data, timestamp)
        self._maybe_cuda_sync()
        t_infer_ms = (time.perf_counter() - t0) * 1000.0
        return control, t_infer_ms

    def run_step(self, input_data: Any, timestamp: float) -> Any:
        """Execute one deterministic CARLA synchronous tick with latency injection."""
        tick = self._tick
        self._tick += 1

        ego_speed, ego_x, ego_y = _extract_ego_telemetry(input_data)
        hazard_active = bool(
            isinstance(input_data, dict) and input_data.get("hazard_active", False)
        )

        # Standard synchronous CARLA mode (wrapper disabled or in warmup)
        if not self.enabled or tick < self.warmup_ticks:
            control, t_infer_ms = self._run_timed_inference(input_data, timestamp)
            applied, src_tick = self._buffer.push_and_pop(tick, control, delay_ticks=0)
            thr, steer, brk = _extract_control_scalars(applied)
            self.telemetry.append(
                StepTimingRecord(
                    tick=tick,
                    t_infer_ms=t_infer_ms,
                    effective_delay_ms=0.0,
                    delay_ticks=0,
                    applied_from_tick=src_tick,
                    queue_depth=self._buffer.queue_depth,
                    throttle=thr,
                    steer=steer,
                    brake=brk,
                    ego_speed_mps=ego_speed,
                    ego_pos_x=ego_x,
                    ego_pos_y=ego_y,
                    hazard_active=hazard_active,
                )
            )
            return applied

        # Latency-injected mode
        if self.delay_mode == "blocking" and tick < self._busy_until_tick:
            # GPU is still busy with an in-flight forward pass; hold previous command.
            applied, src_tick = self._buffer.push_and_pop(tick, None, delay_ticks=0)
            thr, steer, brk = _extract_control_scalars(applied)
            self.telemetry.append(
                StepTimingRecord(
                    tick=tick,
                    t_infer_ms=0.0,
                    effective_delay_ms=0.0,
                    delay_ticks=0,
                    applied_from_tick=src_tick,
                    queue_depth=self._buffer.queue_depth,
                    throttle=thr,
                    steer=steer,
                    brake=brk,
                    ego_speed_mps=ego_speed,
                    ego_pos_x=ego_x,
                    ego_pos_y=ego_y,
                    hazard_active=hazard_active,
                )
            )
            return applied

        new_control, measured_ms = self._run_timed_inference(input_data, timestamp)
        effective_ms = (
            self.synthetic_delay_ms if self.synthetic_delay_ms is not None else measured_ms
        )
        delay_ticks = compute_delay_ticks(effective_ms, tick_ms=self.tick_ms)

        if self.delay_mode == "blocking" and delay_ticks > 0:
            self._busy_until_tick = tick + delay_ticks

        applied, src_tick = self._buffer.push_and_pop(tick, new_control, delay_ticks=delay_ticks)
        thr, steer, brk = _extract_control_scalars(applied)
        self.telemetry.append(
            StepTimingRecord(
                tick=tick,
                t_infer_ms=measured_ms,
                effective_delay_ms=effective_ms,
                delay_ticks=delay_ticks,
                applied_from_tick=src_tick,
                queue_depth=self._buffer.queue_depth,
                throttle=thr,
                steer=steer,
                brake=brk,
                ego_speed_mps=ego_speed,
                ego_pos_x=ego_x,
                ego_pos_y=ego_y,
                hazard_active=hazard_active,
            )
        )
        return applied

    def get_timing_summary(self) -> Dict[str, float]:
        """Compute summary statistics over recorded step timings."""
        if not self.telemetry:
            return {
                "num_ticks": 0.0,
                "mean_t_infer_ms": 0.0,
                "p50_t_infer_ms": 0.0,
                "p95_t_infer_ms": 0.0,
                "mean_delay_ticks": 0.0,
                "max_delay_ticks": 0.0,
                "effective_fps": 0.0,
            }

        infer_samples = sorted(r.t_infer_ms for r in self.telemetry if r.t_infer_ms >= 0.0)
        delay_samples = [r.delay_ticks for r in self.telemetry]

        def _percentile(sorted_vals: List[float], q: float) -> float:
            if not sorted_vals:
                return 0.0
            idx = min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1))))
            return float(sorted_vals[idx])

        mean_ms = sum(infer_samples) / len(infer_samples)
        return {
            "num_ticks": float(len(self.telemetry)),
            "mean_t_infer_ms": mean_ms,
            "p50_t_infer_ms": _percentile(infer_samples, 0.50),
            "p95_t_infer_ms": _percentile(infer_samples, 0.95),
            "mean_delay_ticks": sum(delay_samples) / len(delay_samples),
            "max_delay_ticks": float(max(delay_samples)),
            "effective_fps": (1000.0 / mean_ms) if mean_ms > 0 else 0.0,
        }

    def save_telemetry(self, output_path: Union[str, Path]) -> Path:
        """Persist per-tick telemetry JSON for Member 1/6 comfort & stopping-distance analysis."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "tick_ms": self.tick_ms,
                "enabled": self.enabled,
                "delay_mode": self.delay_mode,
                "synthetic_delay_ms": self.synthetic_delay_ms,
            },
            "summary": self.get_timing_summary(),
            "steps": [asdict(r) for r in self.telemetry],
        }
        with path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        return path
