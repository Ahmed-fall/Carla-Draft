/** Pure helpers for the frame pages: token accounting, axis fitting, SVG paths, text diffs, prompt text. */
import type { Pt } from "./geometry.ts";

export const GRID = { tiles: 2, side: 8 } as const;
export const TOTAL_TOKENS = 512;
/** The model sees the top 359 rows, resized to two 448 px tiles. One block is 56 px there and this big on the 1024 px image. */
export const BLOCK = { w: 1024 / 16, h: 359 / 8 } as const;

/** Index into the 128-long mask (tile-major) to a box on the 1024 x 512 camera image. */
export function blockBox(i: number) {
  const tile = Math.floor(i / 64);
  const row = Math.floor((i % 64) / 8);
  const col = i % 8;
  return { tile, row, col, x: (tile * 8 + col) * BLOCK.w, y: row * BLOCK.h };
}

/** Each merged 2 x 2 block turns four tokens into one. */
export const tokensOf = (mask: readonly boolean[]) => TOTAL_TOKENS - 3 * mask.filter(Boolean).length;

export type Extent = { x0: number; x1: number; y0: number; y1: number };
/** A road-shaped window that holds every point given: ego at the bottom, equal scale on both axes, `aspect` = width / height. */
export function fit(sets: readonly (readonly Pt[])[], aspect: number, min = 16): Extent {
  let fwd = min;
  let back = 0;
  let side = 5;
  for (const s of sets)
    for (const [x, y] of s) {
      fwd = Math.max(fwd, x);
      back = Math.min(back, x);
      side = Math.max(side, Math.abs(y));
    }
  const x0 = back - 4;
  let x1 = fwd * 1.06 + 1;
  let half = side * 1.12 + 1;
  if ((2 * half) / (x1 - x0) < aspect) half = ((x1 - x0) * aspect) / 2;
  else x1 = x0 + (2 * half) / aspect;
  return { x0, x1, y0: -half, y1: half };
}

export const line = (pts: readonly Pt[]) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(2)} ${y.toFixed(2)}`).join("");

/** Speed the plan implies between waypoints, m/s. SimLingo's speed waypoints are 0.25 s apart. */
export const WP_DT = 0.25;
export function impliedSpeed(wps: readonly Pt[]) {
  return wps.map(([x, y], i) => {
    const [px, py] = i ? wps[i - 1] : [0, 0];
    return Math.hypot(x - px, y - py) / WP_DT;
  });
}

/** Position `t` seconds into the speed plan. */
export function along(wps: readonly Pt[], t: number): { p: Pt; heading: number } {
  const pts: Pt[] = [[0, 0], ...wps];
  const u = Math.min(pts.length - 1, Math.max(0, t / WP_DT));
  const i = Math.min(pts.length - 2, Math.floor(u));
  const [a, b] = [pts[i], pts[i + 1]];
  const f = u - i;
  const moving = Math.hypot(b[0] - a[0], b[1] - a[1]) > 0.02;
  return { p: [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f], heading: moving ? Math.atan2(b[1] - a[1], b[0] - a[0]) : 0 };
}

export type Piece = { text: string; kind: "same" | "gone" | "new" };
/** Word diff by longest common subsequence. Sentences here are short, so the quadratic table is fine. */
export function diffWords(before: string, after: string): Piece[] {
  const a = before.split(/\s+/).filter(Boolean);
  const b = after.split(/\s+/).filter(Boolean);
  const t = Array.from({ length: a.length + 1 }, () => new Array<number>(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i--)
    for (let j = b.length - 1; j >= 0; j--) t[i][j] = a[i] === b[j] ? t[i + 1][j + 1] + 1 : Math.max(t[i + 1][j], t[i][j + 1]);
  const out: Piece[] = [];
  const push = (text: string, kind: Piece["kind"]) => {
    const last = out[out.length - 1];
    if (last?.kind === kind) last.text += ` ${text}`;
    else out.push({ text, kind });
  };
  let i = 0;
  let j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) {
      push(a[i], "same");
      i++;
      j++;
    } else if (i < a.length && (j >= b.length || t[i + 1][j] >= t[i][j + 1])) push(a[i++], "gone");
    else push(b[j++], "new");
  }
  return out;
}

/** The wording SimLingo is trained on (drivesplit/causal/adapters/simlingo_adapter.py). */
const PHRASE: Record<number, string> = {
  1: "go left at the next intersection", 2: "go right at the next intersection", 3: "go straight at the next intersection",
  4: "follow the road", 5: "do a lane change to the left", 6: "do a lane change to the right",
};
export type PromptInput = { speed: number; command: number; next_command: number | null; target_points: readonly Pt[] };
export function promptText(f: PromptInput, mode: "target" | "command") {
  const hasTarget = Array.isArray(f.target_points) && f.target_points.length > 0;
  let nav = hasTarget
    ? `Target waypoint: (${f.target_points[0][0].toFixed(2)}, ${f.target_points[0][1].toFixed(2)}).`
    : "Target waypoint: unavailable in this manifest.";
  if (mode === "command") {
    const cmd = PHRASE[f.command] ?? PHRASE[4];
    const next = PHRASE[f.next_command ?? f.command] ?? cmd;
    if (f.command === 4) {
      nav = `Command: ${cmd}${next === cmd ? "" : ` then ${next}`}.`;
    } else if (hasTarget) {
      const [x, y] = f.target_points[0];
      nav = `Command: ${cmd} in ${Math.trunc(Math.hypot(x, y))} meter${next === cmd ? "" : ` then ${next}`}.`;
    } else {
      nav = `Command: ${cmd}${next === cmd ? "" : " then " + next}. (distance unavailable: no target point in manifest)`;
    }
  }
  return `Current speed: ${f.speed.toFixed(1)} m/s. ${nav} What should the ego do next?`;
}

/** Reads "speed in the prompt 9.0 -> 15.0 m/s" and "navigation command 1 -> 2" back into the prompt they describe. */
export function promptAfter(op: string, change: string, f: PromptInput): [before: string, after: string] | null {
  const m = change.match(/(-?\d+(?:\.\d+)?)\s*->\s*(-?\d+(?:\.\d+)?)/);
  if (!m) return null;
  const pair = (key: "speed" | "command") => [m[1], m[2]].map((v) => promptText({ ...f, [key]: Number(v) }, "command")) as [string, string];
  if (op === "ES_SWAP_SPEED") return pair("speed");
  if (op === "CMD_SWAP") return pair("command");
  return null;
}
