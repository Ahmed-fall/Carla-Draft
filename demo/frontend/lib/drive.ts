/** The 2.5 s drive a plan describes, as seen from the car: pose on the plan, pose on the road, and what else moves. */
import { WP_DT } from "./frame-view.ts";
import type { Pt } from "./geometry.ts";
import type { World } from "./scene.ts";

export type Pose = { p: Pt; heading: number; speed: number };

/**
 * Position, heading and speed `t` seconds into the plan, on a smooth curve through the waypoints. Straight segments
 * would snap the heading every 0.25 s, which shows as a jerk through the windscreen. The car starts straight ahead.
 */
export function poseAt(wps: readonly Pt[], t: number): Pose {
  const n = wps.length;
  if (!n) return { p: [0, 0], heading: 0, speed: 0 };
  const at = (i: number): Pt => {
    if (i < 0) return [-wps[0][0], wps[0][1]];
    if (i === 0) return [0, 0];
    if (i <= n) return wps[i - 1];
    const a = n > 1 ? wps[n - 2] : ([0, 0] as Pt);
    return [2 * wps[n - 1][0] - a[0], 2 * wps[n - 1][1] - a[1]];
  };
  const sample = (u: number) => {
    const i = Math.min(n - 1, Math.floor(u));
    const f = u - i;
    const [a, b, c, d] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
    const pos = (j: 0 | 1) => b[j] + 0.5 * f * (c[j] - a[j] + f * (2 * a[j] - 5 * b[j] + 4 * c[j] - d[j] + f * (3 * (b[j] - c[j]) + d[j] - a[j])));
    const vel = (j: 0 | 1) => 0.5 * (c[j] - a[j] + 2 * f * (2 * a[j] - 5 * b[j] + 4 * c[j] - d[j]) + 3 * f * f * (3 * (b[j] - c[j]) + d[j] - a[j]));
    return { p: [pos(0), pos(1)] as Pt, v: [vel(0), vel(1)] as Pt };
  };
  const u = Math.min(n, Math.max(0, t / WP_DT));
  const { p, v } = sample(u);
  // Nearly stopped, the direction of travel is noise: keep the last heading the car really had.
  let heading = 0;
  for (let w = u; w >= 0; w -= 0.1) {
    const q = w === u ? v : sample(w).v;
    if (Math.hypot(...q) > 0.08) {
      heading = Math.atan2(q[1], q[0]);
      break;
    }
  }
  return { p, heading, speed: Math.hypot(...v) / WP_DT };
}

/** The path from the car, carried straight on past its last point (20 m) until it is `reach` metres long. */
export function extend(path: readonly Pt[], reach: number): Pt[] {
  const out: Pt[] = [[0, 0]];
  let len = 0;
  for (const q of path) {
    const p = out[out.length - 1];
    const d = Math.hypot(q[0] - p[0], q[1] - p[1]);
    if (d < 0.01) continue;
    len += d;
    out.push(q);
  }
  if (out.length > 1 && len < reach) {
    const [a, b] = out.slice(-2);
    const d = Math.hypot(b[0] - a[0], b[1] - a[1]);
    out.push([b[0] + ((b[0] - a[0]) / d) * (reach - len), b[1] + ((b[1] - a[1]) / d) * (reach - len)]);
  }
  return out;
}

/** SimLingo steers along the path and takes only its speed from the waypoints: where that puts the car every 0.25 s. */
export function driveOn(path: readonly Pt[], wps: readonly Pt[]): { stops: Pt[]; path: Pt[] } {
  let sum = 0;
  const far = wps.map(([x, y], i) => (sum += Math.hypot(x - (wps[i - 1]?.[0] ?? 0), y - (wps[i - 1]?.[1] ?? 0))));
  const road = extend(path, sum);
  let i = 1;
  let before = 0;
  const stops = far.map((d): Pt => {
    for (; i < road.length; i++) {
      const [a, b] = [road[i - 1], road[i]];
      const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
      if (d <= before + len || i === road.length - 1) {
        const f = Math.min(1, (d - before) / len);
        return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
      }
      before += len;
    }
    return [0, 0];
  });
  return { stops, path: road };
}

/** The same pose measured along a road of curvature `k`: metres driven, metres right of its centre, angle to it. */
export function onRoad(k: number, { p: [x, y], heading }: Pick<Pose, "p" | "heading">) {
  if (Math.abs(k) < 1e-5) return { s: x, lat: y, yaw: heading };
  const a = Math.atan2(k * x, 1 - k * y);
  return { s: a / k, lat: 1 / k - Math.sign(k) * Math.hypot(x, y - 1 / k), yaw: heading - a };
}

/** Points in the first frame's axes, moved into the car's axes at `pose`. */
export function fromCar(pts: readonly Pt[], { p, heading }: Pick<Pose, "p" | "heading">): Pt[] {
  const [c, s] = [Math.cos(heading), Math.sin(heading)];
  return pts.map(([x, y]) => [(x - p[0]) * c + (y - p[1]) * s, -(x - p[0]) * s + (y - p[1]) * c]);
}

const ONCOMING = 8; // m/s
const WALK = 0.7;

/** The drawn street `t` seconds later, from the car's new pose. `cruise` is our speed at the start. */
export function worldAt(world: World, pose: Pose, t: number, cruise: number): World {
  const { s, lat, yaw } = onRoad(world.k, pose);
  return {
    ...world,
    travelled: world.travelled + s,
    ego: { lat, yaw, heading: pose.heading },
    actors: world.actors.map((a) => {
      if (a.kind === "person") return { ...a, s: a.s - s, lat: a.lat + WALK * t, stride: a.stride + t * 4 };
      if (a.kind === "wreck") return { ...a, s: a.s - s, t };
      const moved = a.kind !== "car" ? 0 : a.oncoming ? -ONCOMING * t : a.leads ? a.leads * cruise * t : 0;
      return { ...a, s: a.s - s + moved };
    }),
  };
}
