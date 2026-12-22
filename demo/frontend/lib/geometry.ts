/**
 * SimLingo's front camera and the road it looks down. Constants from drivesplit/policy/geometry.py:
 * camera at (-1.5, 0, 2.0) m, 1024 x 512 px, 110 degree FOV. Ego frame: x forward, y right, metres.
 */
export type Pt = [number, number];
export type Camera = { w: number; h: number; f: number; cx: number; cy: number; z: number; back: number };

export const IMAGE = { w: 1024, h: 512, kept: 359 } as const;

export const SIMLINGO_CAMERA: Camera = {
  w: IMAGE.w,
  h: IMAGE.h,
  f: IMAGE.w / (2 * Math.tan((110 * Math.PI) / 360)),
  cx: IMAGE.w / 2,
  cy: IMAGE.h / 2,
  z: 2,
  back: 1.5,
};

const NEAR = 0.8;

/** Ego-frame point to image pixel; null when it is behind the near plane. */
export function project(cam: Camera, x: number, y: number, z = 0): Pt | null {
  const d = x + cam.back;
  if (d < NEAR) return null;
  return [cam.cx + (cam.f * y) / d, cam.cy + (cam.f * (cam.z - z)) / d];
}

/** Point `s` metres along a road of constant curvature `k` (positive bends right), `lat` metres to its right. */
export function roadPoint(k: number, s: number, lat = 0): Pt {
  if (Math.abs(k) < 1e-5) return [s, lat];
  const a = k * s;
  return [Math.sin(a) / k - lat * Math.sin(a), (1 - Math.cos(a)) / k + lat * Math.cos(a)];
}

/** Curvature of the arc that leaves the origin straight ahead and passes through the point about 20 m down the route. */
export function curvatureOf(route: readonly Pt[]): number {
  const p = route[Math.min(19, route.length - 1)];
  if (!p) return 0;
  const d2 = p[0] ** 2 + p[1] ** 2;
  return d2 < 1 ? 0 : (2 * p[1]) / d2;
}

/** Mean and final displacement between two equal-length trajectories, in metres. */
export function displacement(a: readonly Pt[], b: readonly Pt[]) {
  const d = a.map((p, i) => Math.hypot(p[0] - b[i][0], p[1] - b[i][1]));
  return { ade: d.reduce((s, v) => s + v, 0) / d.length, fde: d[d.length - 1] };
}
