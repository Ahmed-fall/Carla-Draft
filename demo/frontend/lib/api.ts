/**
 * Client for the demo API, contract v1 (demo/backend/app/schemas.py).
 *
 * With NEXT_PUBLIC_API_URL set, the app reads the backend and drops to the bundled copy when it can't be reached, so
 * the talk survives a dead network. Without it (or with NEXT_PUBLIC_API=mock) it always reads the bundled copy.
 */
import type { Pt } from "./geometry.ts";

export type FrameSummary = { id: string; scenario: string; command: number; speed: number; label: string; thumb_url: string };
export type FrameDetail = {
  id: string; scenario: string; route: string; frame: number; image_url: string; tile_urls: [string, string]; speed: number;
  command: number; next_command: number | null; target_points: Pt[]; route_points: Pt[]; gt_commentary: string; label: string;
};
export type MethodInfo = { id: string; name: string; family: "baseline" | "control" | "ours"; rhos: number[]; available: boolean };
export type Drift = { ade_p: number; fde_p: number; ade_w: number; fde_w: number };
export type Prediction = {
  commentary: string; path: Pt[]; speed_wps: Pt[]; merged_mask: boolean[] | null; n_tokens_llm: number; n_tokens_vit: number;
  rho_realized: number; ms_per_frame: number; drift_vs_vanilla: Drift; source: string;
};
export type Intervention = {
  op: string; mode: "held" | "regen"; input_change: string; commentary_after: string | null; path: Pt[] | null;
  speed_wps: Pt[] | null; ade_p: number | null; fde_p: number | null; ade_w: number | null; fde_w: number | null; skipped: string | null;
};
export type Metric = {
  method: string; rho: number; ade_p: number | null; fde_p: number | null; sr_speed: number | null; cis: number | null;
  rho_negate: number | null; flagged: boolean; n_frames: number; ci95: Record<string, [number, number]> | null;
  status: "done" | "pending"; source_run: string | null;
};
export type Profile = { vit_ms: number | null; prefill_ms: number | null; decode_ms: number | null; action_ms: number | null; total_ms: number | null; source_run: string };
export type Overlay = { frame_id?: string | null; rho: number; tile: number; svg_url: string; source_run: string };

/** bundled: no backend configured. offline: configured, but not answering. */
export type Source = "api" | "bundled" | "offline";

export const API_URL = process.env.NEXT_PUBLIC_API === "mock" ? "" : (process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/$/, "");
export const FAKE_RUN = "seed_fake";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function json<T>(url: string, timeout = 6000): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, { signal: AbortSignal.timeout(timeout) });
  } catch {
    throw new ApiError(0, "The demo API didn’t answer.");
  }
  if (!res.ok) {
    const body = (await res.json().catch(() => null)) as { detail?: string } | null;
    throw new ApiError(res.status, body?.detail ?? `The demo API answered ${res.status}.`);
  }
  return res.json() as Promise<T>;
}

export async function detectSource(): Promise<Source> {
  if (!API_URL) return "bundled";
  try {
    await json(`${API_URL}/api/health`, 2500);
    return "api";
  } catch {
    return "offline";
  }
}

type Bundle = { frame: FrameDetail; predictions: Record<string, Prediction>; interventions: Record<string, Intervention[]> };
const bundles = new Map<string, Promise<Bundle>>();
function bundle(id: string) {
  let b = bundles.get(id);
  if (!b) {
    b = json<Bundle>(`/mock/frames/${encodeURIComponent(id)}.json`).catch((e: ApiError) => {
      bundles.delete(id);
      throw e.status === 404 ? new ApiError(404, "There’s no frame with this id.") : e;
    });
    bundles.set(id, b);
  }
  return b;
}
const key = (method: string, rho: number) => `${method}@${rho === 1 ? "1.0" : rho}`;

export type Collections = { frames: FrameSummary[]; methods: MethodInfo[]; metrics: Metric[]; profile: Profile; overlays: Overlay[] };
export function getCollection<K extends keyof Collections>(src: Source, name: K): Promise<Collections[K]> {
  return json(src === "api" ? `${API_URL}/api/${name}` : `/mock/${name}.json`);
}

export function getFrame(src: Source, id: string): Promise<FrameDetail> {
  return src === "api" ? json(`${API_URL}/api/frames/${encodeURIComponent(id)}`) : bundle(id).then((b) => b.frame);
}

export async function getPrediction(src: Source, id: string, method: string, rho: number): Promise<Prediction> {
  if (src === "api") return json(`${API_URL}/api/frames/${encodeURIComponent(id)}/predictions?method=${method}&rho=${rho}`);
  const p = (await bundle(id)).predictions[key(method, rho)];
  if (!p) throw new ApiError(404, `No stored result for ${method} at ρ = ${rho}.`);
  return p;
}

export async function getInterventions(src: Source, id: string): Promise<Intervention[]> {
  if (src === "api") return json(`${API_URL}/api/frames/${encodeURIComponent(id)}/interventions?method=vanilla&rho=1`);
  return (await bundle(id)).interventions["vanilla@1.0"];
}
