#!/usr/bin/env python3
"""Member 1 Verification Gate: Synthetic 500 ms Delay Emergency-Braking Test.

Verifies `LatencyInjectedAgent` on a deterministic 20 Hz (dt = 50 ms) kinematic
emergency-braking scenario:
  - Ego vehicle cruises at v0 = 15.0 m/s (54 km/h).
  - Sudden hazard appears at tick 20 (t = 1.00 s).
  - Ideal reactive agent immediately commands full brake (decel = -6.0 m/s^2).
  - Compares 0 ms delay (d = 0 ticks) vs synthetic 500 ms delay (d = 10 ticks).
  - Asserts:
      1. Exact 10-tick actuation delay before braking engages.
      2. Exact extra stopping distance delta_x = v0 * 0.5 s = 7.50 m.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, Tuple

from drivesplit.carla.latency_wrapper import ControlCommand, LatencyInjectedAgent
from drivesplit.carla.metrics import compute_comfort_metrics, compute_stopping_distance


class _EmergencyBrakeReactiveAgent:
    """Cruises at target speed until `hazard_active=True`, then slams full brake."""

    def run_step(self, input_data: Dict[str, Any], timestamp: float) -> ControlCommand:
        if input_data.get("hazard_active", False):
            return ControlCommand(throttle=0.0, steer=0.0, brake=1.0)
        return ControlCommand(throttle=0.25, steer=0.0, brake=0.0)


def simulate_emergency_brake(
    synthetic_delay_ms: float | None,
    *,
    v0_mps: float = 15.0,
    max_decel_mps2: float = 6.0,
    hazard_tick: int = 20,
    total_ticks: int = 120,
    dt_s: float = 0.05,
    delay_mode: str = "fifo",
) -> Tuple[int, float, float]:
    """Run deterministic 1D kinematic emergency-braking rollout.

    Returns:
        `(first_brake_tick, stopping_distance_m, rms_jerk_mps3)`
    """
    wrapper = LatencyInjectedAgent(
        _EmergencyBrakeReactiveAgent(),
        tick_ms=dt_s * 1000.0,
        enabled=(synthetic_delay_ms is not None and synthetic_delay_ms > 0.0),
        delay_mode=delay_mode,
        cuda_sync=False,
        synthetic_delay_ms=synthetic_delay_ms,
        initial_control=ControlCommand(throttle=0.25, steer=0.0, brake=0.0),
    )

    x_m = 0.0
    v_mps = v0_mps
    first_brake_tick = -1
    speeds = []

    for tick in range(total_ticks):
        hazard = tick >= hazard_tick
        sensor_pkt = {
            "speed": v_mps,
            "ego_pos_xy": (x_m, 0.0),
            "hazard_active": hazard,
        }
        cmd = wrapper.run_step(sensor_pkt, tick * dt_s)
        if cmd.brake >= 0.99 and first_brake_tick < 0:
            first_brake_tick = tick

        # 1D kinematic update: constant speed while cruising, constant decel when braking
        accel = -max_decel_mps2 * cmd.brake if v_mps > 0.0 else 0.0
        v_next = max(0.0, v_mps + accel * dt_s)
        x_m += 0.5 * (v_mps + v_next) * dt_s
        v_mps = v_next
        speeds.append(v_mps)

    stop_dist = compute_stopping_distance(wrapper.telemetry, dt_s=dt_s)
    assert stop_dist is not None
    comfort = compute_comfort_metrics(speeds, dt_s=dt_s)
    return first_brake_tick, stop_dist, comfort.rms_jerk_mps3


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify LatencyInjectedAgent on a synthetic 500 ms delay test.")
    parser.add_argument("--delay-ms", type=float, default=500.0)
    parser.add_argument("--speed-mps", type=float, default=15.0)
    parser.add_argument("--mode", choices=("fifo", "blocking"), default="fifo")
    args = parser.parse_args()

    hazard_tick = 20
    tick_ms = 50.0
    expected_lag_ticks = int(args.delay_ms // tick_ms)
    expected_extra_dist = args.speed_mps * (expected_lag_ticks * (tick_ms / 1000.0))

    b_tick_0, stop_0, jerk_0 = simulate_emergency_brake(
        synthetic_delay_ms=None,
        v0_mps=args.speed_mps,
        hazard_tick=hazard_tick,
        delay_mode=args.mode,
    )
    b_tick_d, stop_d, jerk_d = simulate_emergency_brake(
        synthetic_delay_ms=args.delay_ms,
        v0_mps=args.speed_mps,
        hazard_tick=hazard_tick,
        delay_mode=args.mode,
    )

    observed_lag_ticks = b_tick_d - b_tick_0
    observed_extra_dist = stop_d - stop_0

    print("=== Member 1 Synthetic Delay Verification ===")
    print(f"Mode:                  {args.mode}")
    print(f"Cruising speed v0:     {args.speed_mps:.2f} m/s")
    print(f"Synthetic delay:       {args.delay_ms:.1f} ms (expected d = {expected_lag_ticks} ticks)")
    print(f"0 ms   -> brake tick: {b_tick_0:3d}, stopping dist: {stop_0:6.2f} m, RMS jerk: {jerk_0:.2f} m/s^3")
    print(f"{args.delay_ms:5.0f}ms -> brake tick: {b_tick_d:3d}, stopping dist: {stop_d:6.2f} m, RMS jerk: {jerk_d:.2f} m/s^3")
    print(f"Observed lag:          {observed_lag_ticks} ticks (expected {expected_lag_ticks})")
    print(f"Extra stopping dist:   +{observed_extra_dist:.3f} m (expected +{expected_extra_dist:.3f} m)")

    assert observed_lag_ticks == expected_lag_ticks, (
        f"Expected {expected_lag_ticks} tick lag, observed {observed_lag_ticks}"
    )
    assert abs(observed_extra_dist - expected_extra_dist) < 1e-6, (
        f"Expected +{expected_extra_dist:.3f} m extra stopping distance, observed +{observed_extra_dist:.3f} m"
    )
    print("PASS: Synthetic 500 ms tick-delay wrapper verified!")


if __name__ == "__main__":
    main()
