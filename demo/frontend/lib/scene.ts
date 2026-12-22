/**
 * A small driving scene drawn on a 2D canvas through a pinhole camera.
 *
 * The SimLingo dataset's licence doesn't let us redistribute its camera frames, so the public pages and the simulated
 * demo draw this instead. It is an illustration: nothing here comes from the model.
 */
import { project, roadPoint, type Camera, type Pt } from "./geometry.ts";

export type Box = { x: number; y: number; w: number; h: number; weight: number };
export type Actor =
  | { kind: "car"; s: number; lat: number; color: string; oncoming?: boolean; leads?: boolean }
  | { kind: "person"; s: number; lat: number; stride: number }
  | { kind: "light"; s: number; lat: number; state: "red" | "green" }
  | { kind: "cones"; s: number; lat: number };
export type Prop = { kind: "tree" | "house" | "tower" | "lamp"; s: number; lat: number; w: number; d: number; h: number; tone: number };
/** Where the car is on the road: metres right of its lane's centre, angle to the road, and total turn since the first frame. */
export type Ego = { lat: number; yaw: number; heading: number };
export type World = { k: number; travelled: number; props: Prop[]; actors: Actor[]; horizonShift: number; ego?: Ego };

type Palette = {
  sky: [string, string]; hills: string; ground: string; verge: string; road: string; paint: string;
  walls: [string, string, string]; sides: [string, string, string]; glass: string; lit: string;
  leaf: [string, string]; trunk: string; metal: string; skin: string; coat: string; bonnet: string;
};

const DAY: Palette = {
  sky: ["#b4cbdd", "#e6edf1"], hills: "#a9bac6", ground: "#a5b18d", verge: "#c6c8c4", road: "#626b75", paint: "#f4f1e4",
  walls: ["#d8c5a9", "#b9c2c9", "#c98f6f"], sides: ["#bca88b", "#98a3ad", "#a87257"], glass: "#6d8296", lit: "#6d8296",
  leaf: ["#5c8560", "#47704f"], trunk: "#6d5846", metal: "#4a535e", skin: "#c58f6d", coat: "#a02c4f", bonnet: "#20262e",
};
const NIGHT: Palette = {
  sky: ["#0f1620", "#2b3a4e"], hills: "#1a2532", ground: "#18221f", verge: "#38414b", road: "#262d36", paint: "#d9d5c4",
  walls: ["#2c3440", "#252f3b", "#33303a"], sides: ["#212832", "#1c242e", "#28252e"], glass: "#1b2530", lit: "#e9b765",
  leaf: ["#1c3530", "#152a27"], trunk: "#1a1d20", metal: "#111820", skin: "#b98666", coat: "#d8466f", bonnet: "#0b0f14",
};
export const palette = (night: boolean) => (night ? NIGHT : DAY);

const ROAD_HALF = 5.4;
const LANE = 3.5;
export const LOOP = 192;

export function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function hash(s: string) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

/** `quietLeft` keeps the left side low, so a headline can sit on open sky. */
export function makeProps(seed: number, quietLeft = false): Prop[] {
  const r = rng(seed);
  const out: Prop[] = [];
  for (let s = 0; s < LOOP; s += 12) {
    for (const side of [-1, 1] as const) {
      const low = quietLeft && side < 0;
      const j = s + r() * 5;
      const roll = r();
      const tone = Math.floor(r() * 3);
      if (roll < (low ? 0.7 : 0.38)) out.push({ kind: "tree", s: j, lat: side * (9.5 + r() * 5), w: 1.5 + r(), d: 0, h: low ? 3 + r() : 4.5 + r() * 2.5, tone });
      else if (low || roll < 0.6) out.push({ kind: "house", s: j, lat: side * (low ? 17 : 13), w: 8, d: 8, h: 3.4 + r() * 1.4, tone });
      else out.push({ kind: "tower", s: j, lat: side * (13 + r() * 4), w: 10, d: 10, h: 8 + r() * 5, tone });
      if (s % 36 === 0 && !low) out.push({ kind: "lamp", s: j + 6, lat: side * 7, w: 0.2, d: 0, h: 6.5, tone });
    }
  }
  return out;
}

type Ctx = CanvasRenderingContext2D;

function poly(ctx: Ctx, pts: (Pt | null)[], fill: string) {
  if (pts.some((p) => !p)) return;
  ctx.fillStyle = fill;
  ctx.beginPath();
  (pts as Pt[]).forEach(([u, v], i) => (i ? ctx.lineTo(u, v) : ctx.moveTo(u, v)));
  ctx.closePath();
  ctx.fill();
}

export function drawScene(ctx: Ctx, cam: Camera, world: World, night: boolean) {
  const p = palette(night);
  const { k, travelled } = world;
  const ego = world.ego ?? { lat: 0, yaw: 0, heading: 0 };
  const [cos, sin] = [Math.cos(ego.yaw), Math.sin(ego.yaw)];
  const at = (s: number, lat: number, z = 0) => {
    const [x, y] = roadPoint(k, s, lat);
    const side = y - ego.lat;
    return project(cam, x * cos + side * sin, side * cos - x * sin, z);
  };
  // On a tight bend the arc would turn back on itself; stop before it does.
  const reach = Math.min(150, Math.abs(k) > 1e-5 ? 1.35 / Math.abs(k) : 150);
  const { w, h, cy } = cam;

  const sky = ctx.createLinearGradient(0, 0, 0, cy);
  sky.addColorStop(0, p.sky[0]);
  sky.addColorStop(1, p.sky[1]);
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, cy + 1);
  ctx.fillStyle = p.hills;
  ctx.beginPath();
  ctx.moveTo(0, cy + 1);
  const shift = world.horizonShift;
  for (let i = 0; i <= 48; i++) {
    const u = i / 48;
    // Far hills only move when the car turns.
    const x = u + (ego.heading * cam.f) / w;
    const y = Math.sin(x * 7 + shift) * 0.3 + Math.sin(x * 17 + shift * 1.7) * 0.18 + 0.62;
    ctx.lineTo(u * w, cy - y * h * 0.055);
  }
  ctx.lineTo(w, cy + 1);
  ctx.fill();
  ctx.fillStyle = p.ground;
  ctx.fillRect(0, cy, w, h - cy);

  const strip = (a: number, b: number, l: number, r: number, fill: string, z = 0) => {
    const from = Math.max(-0.6, a);
    const to = Math.min(reach, b);
    if (to <= from) return;
    const left: (Pt | null)[] = [];
    const right: (Pt | null)[] = [];
    // Short steps near the car, long ones far away.
    for (let s = from; ; s = Math.min(to, s + 0.6 + s * 0.09)) {
      left.push(at(s, l, z));
      right.push(at(s, r, z));
      if (s >= to) break;
    }
    // On a bend one edge can start behind the camera; drop those points, not the whole road.
    poly(ctx, [...left, ...right.reverse()].filter((q) => q !== null), fill);
  };
  strip(-1, reach, -ROAD_HALF - 2.2, ROAD_HALF + 2.2, p.verge);
  strip(-1, reach, -ROAD_HALF, ROAD_HALF, p.road);
  strip(-1, reach, -ROAD_HALF + 0.25, -ROAD_HALF + 0.42, p.paint);
  strip(-1, reach, ROAD_HALF - 0.42, ROAD_HALF - 0.25, p.paint);
  for (let s = -(travelled % 8); s < Math.min(reach, 90); s += 8) strip(s, s + 3.4, -LANE / 2 - 0.09, -LANE / 2 + 0.09, p.paint);

  for (const a of world.actors) {
    if (a.kind !== "person") continue;
    for (let l = -ROAD_HALF + 0.7; l < ROAD_HALF - 0.5; l += 1.15) strip(a.s - 1.4, a.s + 1.4, l, l + 0.6, p.paint);
  }

  /** A box on the road grid: face towards us, plus the side that faces the road. */
  const box = (s: number, lat: number, bw: number, d: number, z0: number, z1: number, front: string, side: string) => {
    const l = lat - bw / 2;
    const r = lat + bw / 2;
    const near = Math.max(s, -0.4);
    const inner = lat > 0 ? l : r;
    const centre = Math.abs(lat) < bw / 2;
    if (!centre) poly(ctx, [at(near, inner, z0), at(s + d, inner, z0), at(s + d, inner, z1), at(near, inner, z1)], side);
    if (z1 < cam.z) poly(ctx, [at(near, l, z1), at(near, r, z1), at(s + d, r, z1), at(s + d, l, z1)], side);
    if (s > -0.4) poly(ctx, [at(s, l, z0), at(s, r, z0), at(s, r, z1), at(s, l, z1)], front);
    return { l, r, inner, near };
  };

  const drawProp = (o: Prop, s: number) => {
    if (o.kind === "tree") {
      const base = at(s, o.lat);
      const top = at(s, o.lat, o.h);
      if (!base || !top) return;
      const m = (base[1] - top[1]) / o.h;
      ctx.fillStyle = p.trunk;
      ctx.fillRect(base[0] - m * 0.13, base[1] - m * o.h * 0.5, m * 0.26, m * o.h * 0.5);
      ctx.fillStyle = p.leaf[1];
      ctx.beginPath();
      ctx.ellipse(base[0], base[1] - m * o.h * 0.62, m * o.w, m * o.h * 0.38, 0, 0, 7);
      ctx.fill();
      ctx.fillStyle = p.leaf[0];
      ctx.beginPath();
      ctx.ellipse(base[0] - m * 0.25, base[1] - m * o.h * 0.7, m * o.w * 0.72, m * o.h * 0.27, 0, 0, 7);
      ctx.fill();
      return;
    }
    if (o.kind === "lamp") {
      const base = at(s, o.lat);
      const top = at(s, o.lat, o.h);
      const arm = at(s, o.lat - Math.sign(o.lat) * 1.8, o.h);
      if (!base || !top || !arm) return;
      ctx.strokeStyle = p.metal;
      ctx.lineWidth = Math.max(1, (base[1] - top[1]) * 0.02);
      ctx.beginPath();
      ctx.moveTo(...base);
      ctx.lineTo(...top);
      ctx.lineTo(...arm);
      ctx.stroke();
      if (night) {
        ctx.fillStyle = p.lit;
        ctx.fillRect(arm[0] - ctx.lineWidth, arm[1], ctx.lineWidth * 3, ctx.lineWidth * 1.4);
      }
      return;
    }
    const { inner, near, l } = box(s, o.lat, o.w, o.d, 0, o.h, p.walls[o.tone], p.sides[o.tone]);
    if (s > 85) return;
    // Windows: the fine detail that a coarse patch throws away.
    const floors = Math.max(1, Math.floor(o.h / 3));
    for (let f = 0; f < floors; f++) {
      const z = 1 + f * 3;
      for (let i = 0; i < 4; i++) {
        const lit = night && (i * 7 + f * 5 + o.tone * 3 + Math.round(o.w)) % 3 === 0;
        const fill = lit ? p.lit : p.glass;
        const a = s + 1 + i * 2.2;
        if (a > near) poly(ctx, [at(a, inner, z), at(a + 1.3, inner, z), at(a + 1.3, inner, z + 1.4), at(a, inner, z + 1.4)], fill);
        const b = l + 1 + i * 2.2;
        if (s > 0) poly(ctx, [at(s, b, z), at(s, b + 1.3, z), at(s, b + 1.3, z + 1.4), at(s, b, z + 1.4)], fill);
      }
    }
  };

  const drawActor = (a: Actor) => {
    if (a.kind === "car") {
      const shade = `color-mix(in oklab, ${a.color} 72%, black)`;
      poly(ctx, [at(a.s - 0.2, a.lat - 1.05), at(a.s - 0.2, a.lat + 1.05), at(a.s + 4.5, a.lat + 1.05), at(a.s + 4.5, a.lat - 1.05)], "rgb(8 12 18 / .35)");
      box(a.s, a.lat, 1.9, 4.3, 0.28, 0.95, a.color, shade);
      box(a.s + 0.7, a.lat, 1.65, 2.4, 0.95, 1.5, p.glass, shade);
      if (a.s < 9 && Math.abs(a.lat) > 1) {
        // Close by, the side fills the windscreen: give it windows and wheels.
        const face = (l: number) => a.lat - Math.sign(a.lat) * l;
        const pane = (s0: number, s1: number, l: number, z0: number, z1: number, fill: string) =>
          poly(ctx, [at(a.s + s0, face(l), z0), at(a.s + s1, face(l), z0), at(a.s + s1, face(l), z1), at(a.s + s0, face(l), z1)], fill);
        pane(0.85, 1.8, 0.83, 1.02, 1.4, p.glass);
        pane(1.95, 2.95, 0.83, 1.02, 1.4, p.glass);
        for (const w of [0.55, 3.05]) pane(w, w + 0.7, 0.96, 0.02, 0.6, p.bonnet);
      }
      const lamp = a.oncoming ? (night ? "#fff3cf" : "#f6f0dc") : "#d8322b";
      for (const e of [-0.78, 0.46]) poly(ctx, [at(a.s - 0.01, a.lat + e, 0.66), at(a.s - 0.01, a.lat + e + 0.32, 0.66), at(a.s - 0.01, a.lat + e + 0.32, 0.84), at(a.s - 0.01, a.lat + e, 0.84)], lamp);
      return;
    }
    if (a.kind === "cones") {
      for (let i = 0; i < 4; i++) {
        const s = a.s + i * 2;
        poly(ctx, [at(s, a.lat - 0.28 - i * 0.35), at(s, a.lat + 0.28 - i * 0.35), at(s, a.lat - i * 0.35, 0.8)], "#e8641f");
      }
      return;
    }
    const base = at(a.s, a.lat);
    const one = at(a.s, a.lat, 1);
    if (!base || !one) return;
    const m = base[1] - one[1];
    if (a.kind === "person") {
      const step = Math.sin(a.stride) * 0.22;
      ctx.lineCap = "round";
      ctx.strokeStyle = p.metal;
      ctx.lineWidth = m * 0.15;
      for (const d of [step, -step]) {
        ctx.beginPath();
        ctx.moveTo(base[0], base[1] - m * 0.85);
        ctx.lineTo(base[0] + m * d, base[1] - m * 0.05);
        ctx.stroke();
      }
      ctx.strokeStyle = p.coat;
      ctx.lineWidth = m * 0.36;
      ctx.beginPath();
      ctx.moveTo(base[0], base[1] - m * 0.9);
      ctx.lineTo(base[0], base[1] - m * 1.28);
      ctx.stroke();
      ctx.fillStyle = p.skin;
      ctx.beginPath();
      ctx.arc(base[0], base[1] - m * 1.62, m * 0.14, 0, 7);
      ctx.fill();
      return;
    }
    ctx.fillStyle = p.metal;
    ctx.fillRect(base[0] - m * 0.07, base[1] - m * 4, m * 0.14, m * 4);
    ctx.fillRect(base[0] - m * 0.24, base[1] - m * 5.1, m * 0.48, m * 1.25);
    const lamps = [["#ff4436", a.state === "red"], ["#5b4a22", false], ["#2fd07a", a.state === "green"]] as const;
    lamps.forEach(([c, on], i) => {
      ctx.fillStyle = on ? c : "rgb(255 255 255 / .12)";
      ctx.beginPath();
      ctx.arc(base[0], base[1] - m * (4.88 - i * 0.37), m * 0.14, 0, 7);
      ctx.fill();
    });
  };

  const items: { s: number; draw: () => void }[] = [];
  for (const o of world.props) {
    const s = ((((o.s - travelled) % LOOP) + LOOP) % LOOP) - 12;
    if (s < reach && s + o.d > 0.3) items.push({ s, draw: () => drawProp(o, s) });
  }
  for (const a of world.actors) if (a.s > (a.kind === "car" ? -1.2 : 0) && a.s < reach) items.push({ s: a.s, draw: () => drawActor(a) });
  items.sort((a, b) => b.s - a.s).forEach((i) => i.draw());
}

/** The car's own bonnet: the part SimLingo's crop removes (the bottom 153 of 512 rows). */
export function drawBonnet(ctx: Ctx, w: number, h: number, night: boolean) {
  ctx.fillStyle = palette(night).bonnet;
  ctx.beginPath();
  ctx.moveTo(w * 0.24, h);
  ctx.bezierCurveTo(w * 0.27, h * 0.78, w * 0.36, h * 0.74, w * 0.5, h * 0.74);
  ctx.bezierCurveTo(w * 0.64, h * 0.74, w * 0.73, h * 0.78, w * 0.76, h);
  ctx.fill();
  ctx.fillStyle = "rgb(255 255 255 / .08)";
  ctx.beginPath();
  ctx.ellipse(w * 0.5, h * 0.79, w * 0.14, h * 0.02, 0, 0, 7);
  ctx.fill();
}

/** Screen boxes of what a driver must not miss. */
export function hazardBoxes(cam: Camera, world: World): Box[] {
  const out: Box[] = [];
  for (const a of world.actors) {
    if (a.s < 1 || a.s > 80) continue;
    const [z0, z1, hw, weight] = a.kind === "car" ? [0, 1.6, 1.1, 0.9] : a.kind === "person" ? [0, 1.9, 0.6, 1.2] : a.kind === "light" ? [3.7, 5.2, 0.5, 1] : [0, 1, 1.4, 0.8];
    const [x, y] = roadPoint(world.k, a.s, a.lat);
    const lo = project(cam, x, y - hw, z0);
    const hi = project(cam, x, y + hw, z1);
    if (lo && hi) out.push({ x: lo[0], y: hi[1], w: hi[0] - lo[0], h: lo[1] - hi[1], weight });
  }
  return out;
}

/** The lane the car is about to drive, as image rows: v -> [centre u, half width]. The map-free prior of M3, in spirit. */
export function corridor(cam: Camera, k: number) {
  const pts: { v: number; u: number; hw: number }[] = [];
  const reach = Math.min(70, Math.abs(k) > 1e-5 ? 1.2 / Math.abs(k) : 70);
  for (let s = 0; s <= reach; s += 0.5 + s * 0.08) {
    const a = project(cam, ...roadPoint(k, s, -1.75));
    const b = project(cam, ...roadPoint(k, s, 1.75));
    if (a && b) pts.push({ v: (a[1] + b[1]) / 2, u: (a[0] + b[0]) / 2, hw: Math.abs(b[0] - a[0]) / 2 });
  }
  const top = pts.length ? pts[pts.length - 1].v : 0;
  return (u: number, v: number) => {
    if (v < top - 6 || !pts.length) return 0;
    const i = pts.findIndex((q) => q.v <= v);
    const q = i < 0 ? pts[pts.length - 1] : pts[i];
    const off = Math.max(0, Math.abs(u - q.u) - q.hw) / (cam.w * 0.05);
    return Math.exp(-off * off);
  };
}

/** A fixed scene for one simulated demo frame, matched to its command, decision label and scenario. */
export function worldForFrame(f: { id: string; label: string; scenario: string; k: number; speed?: number; command?: number }): World {
  const seed = hash(f.id);
  const r = rng(seed);
  const actors: Actor[] = [];
  const cars = ["#b8bfc6", "#2f5d8c", "#a63a32", "#d9d4c7"];
  const color = cars[Math.floor(r() * cars.length)];
  if (f.label === "stop") actors.push({ kind: "car", s: 7.5, lat: 0, color });
  // The crossing sits past the end of the 2.5 s plan, so playing the plan never reaches the person on it.
  const crossing = f.label === "slow" || f.scenario === "PedestrianCrossing";
  if (crossing) actors.push({ kind: "person", s: Math.max(14, (f.speed ?? 0) * 2.7 + 5), lat: -1.5 + r() * 3, stride: 1 });
  if (f.label === "keep" && !crossing) actors.push({ kind: "car", s: 26, lat: 0, color, leads: true });
  if (/Obstacle|Accident/.test(f.scenario)) actors.push({ kind: "cones", s: 11, lat: 4.6 });
  if (/Parked|Hazard/.test(f.scenario)) actors.push({ kind: "car", s: 15, lat: 4.4, color: cars[(seed >> 3) % 4] });
  if (/Junction|Emergency/.test(f.scenario)) actors.push({ kind: "light", s: 24, lat: 6.4, state: f.label === "accel" ? "green" : "red" });
  // No oncoming traffic in the lane a "change lane left" frame moves into.
  if (r() > 0.45 && f.command !== 5) actors.push({ kind: "car", s: 18 + r() * 20, lat: -3.5, color: cars[(seed >> 5) % 4], oncoming: true });
  return { k: f.k, travelled: r() * LOOP, props: makeProps(seed), actors, horizonShift: r() * 6 };
}
