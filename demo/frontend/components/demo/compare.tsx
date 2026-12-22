"use client";

import { useState, type CSSProperties } from "react";
import type { Prediction } from "@/lib/api";
import { METHODS, methodColor } from "@/lib/content";
import { fit } from "@/lib/frame-view";
import { curvatureOf } from "@/lib/geometry";
import { useCollection, useFrame, usePredictions, useSimulated } from "@/lib/queries";
import { parseRho, useQueryState } from "@/lib/use-query-state";
import { NumberRoll } from "../number-roll";
import { Bev } from "./bev";
import { Overlay, Picture, Stage } from "./camera-view";
import { BudgetSlider, Swatch } from "./controls";
import { FrameHead } from "./frame-head";
import { DataNotice, ErrorNote } from "./states";

const DEFAULT = ["vanilla", "random_split", "apt", "tome"];

function parsePicks(raw: string | null) {
  const asked = [...new Set(raw?.split(","))].filter((m) => m in METHODS);
  return asked.length >= 2 ? asked.slice(0, 4) : DEFAULT;
}

function blockNote(method: string, mask: Prediction["merged_mask"], block: number | null) {
  if (!mask) return "Works token by token, so there’s no block map";
  if (block !== null) return mask[block] ? "This block: merged, 1 token" : "This block: split, 4 tokens";
  return method === "vanilla" ? "Every block keeps its 4 tokens" : METHODS[method].how.split(". ")[0].replace(/\.$/, "");
}

export function Compare({ id }: { id: string }) {
  const [params, set] = useQueryState();
  const rho = parseRho(params.get("rho"));
  const methods = useCollection("methods").data;
  const picks = parsePicks(params.get("m"));
  const frame = useFrame(id);
  const simulated = useSimulated();
  const preds = usePredictions(id, picks.map((method) => ({ method, rho: method === "vanilla" ? 1 : rho })));
  const [block, setBlock] = useState<number | null>(null);
  const [point, setPoint] = useState<number | null>(null);
  const f = frame.data;
  const tracks = preds.map((q) => q.data);
  // One window for every column, or the paths couldn't be compared by eye.
  const extent = f && fit([f.route_points.slice(0, 20), ...tracks.flatMap((t) => (t ? [t.path, t.speed_wps] : []))], 1.15);
  const base = picks.includes("vanilla") ? tracks[picks.indexOf("vanilla")] : undefined;
  const toggle = (m: string) => set({ m: (picks.includes(m) ? picks.filter((x) => x !== m) : [...picks, m]).join(",") });

  if (frame.error) {
    return (
      <>
        <DataNotice />
        <div className="wrap-app py-12"><ErrorNote error={frame.error} retry={frame.refetch} /></div>
      </>
    );
  }
  return (
    <>
      <DataNotice />
      <div className="wrap-app pb-20">
        <FrameHead id={id} tab="compare" frame={f} />
        <div className="flex flex-wrap items-end gap-x-10 gap-y-4 pb-6">
          <div>
            <p id="pick" className="mb-2 text-ui font-semibold">Methods, two to four</p>
            <div role="group" aria-labelledby="pick" className="seg min-h-11">
              {methods?.map((m) => {
                const on = picks.includes(m.id);
                const stuck = on ? picks.length <= 2 : picks.length >= 4;
                return (
                  <button
                    key={m.id}
                    type="button"
                    aria-pressed={on}
                    disabled={!m.available || stuck}
                    onClick={() => toggle(m.id)}
                    title={!m.available ? "Not trained yet" : stuck && !on ? "Remove one first" : METHODS[m.id]?.how}
                    className={stuck && m.available ? "no-underline!" : ""}
                  >
                    {METHODS[m.id]?.short ?? m.name}
                  </button>
                );
              })}
            </div>
          </div>
          <div className="w-64">
            <p className="text-ui font-semibold">Budget ρ</p>
            <BudgetSlider rho={rho} onChange={(r) => set({ rho: String(r) })} />
          </div>
        </div>

        <div className="grid gap-x-5 gap-y-12 sm:grid-cols-2 xl:grid-cols-[repeat(var(--n),minmax(0,1fr))]" style={{ "--n": picks.length } as CSSProperties}>
          {picks.map((m, i) => {
            const p = tracks[i];
            const name = METHODS[m].short;
            const here = point !== null && p && base ? Math.hypot(p.path[point][0] - base.path[point][0], p.path[point][1] - base.path[point][1]) : null;
            return (
              <section key={m} aria-label={name} data-testid="column">
                <h2 className="mb-2 flex items-center gap-2 text-title font-semibold"><span className="mb-1 flex"><Swatch id={m} /></span>{name}</h2>
                {preds[i].error ? (
                  <ErrorNote error={preds[i].error} retry={preds[i].refetch} />
                ) : (
                  <>
                    <Stage>
                      {f && <Picture frame={{ ...f, k: curvatureOf(f.route_points) }} src={f.image_url} simulated={simulated} width={720} alt={`Camera frame with ${name}’s token blocks`} />}
                      {p && <Overlay mask={p.merged_mask} showCrop hover={block} onHover={setBlock} />}
                    </Stage>
                    <p className="mt-2 min-h-12 text-ui text-ink-2">{p && blockNote(m, p.merged_mask, block)}</p>
                    {p && extent ? (
                      <Bev className="mt-1" extent={extent} plan={p} color={methodColor(m)} name={name} base={m === "vanilla" ? null : base} hover={point} onHover={setPoint} />
                    ) : (
                      <div className="skeleton mt-1 aspect-[1.15]" />
                    )}
                    <dl className="num mt-3 grid grid-cols-[1fr_auto] gap-y-1 text-ui [&>dd]:text-right [&>dd]:font-semibold [&>dt]:text-ink-2">
                      <dt>Image tokens</dt>
                      <dd>{p && <NumberRoll value={p.n_tokens_llm} />}</dd>
                      <dt>{point === null ? "Path drift, mean" : `Path drift ${point + 1} m ahead`}</dt>
                      <dd>{p && `${(here ?? p.drift_vs_vanilla.ade_p).toFixed(2)} m`}</dd>
                      <dt>Speed drift, mean</dt>
                      <dd>{p && <NumberRoll value={p.drift_vs_vanilla.ade_w} digits={2} unit="m" />}</dd>
                      <dt>Time per frame</dt>
                      <dd>{p && <NumberRoll value={p.ms_per_frame} unit="ms" />}</dd>
                    </dl>
                    <p className="mt-3 border-t border-line pt-3 text-ui">{p?.commentary}</p>
                  </>
                )}
              </section>
            );
          })}
        </div>
        <p className="mt-8 max-w-[70ch] text-ui text-ink-2">Point at a block or a path to see the same spot in every column. The dashed line is vanilla.</p>
      </div>
    </>
  );
}
