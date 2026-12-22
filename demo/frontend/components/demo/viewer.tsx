"use client";

import { Play, Square } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { driveOn, poseAt } from "@/lib/drive";
import { LABELS, METHODS, methodColor } from "@/lib/content";
import { fit, impliedSpeed, promptText, TOTAL_TOKENS, WP_DT } from "@/lib/frame-view";
import { curvatureOf, type Pt } from "@/lib/geometry";
import { useCollection, useFrame, usePrediction, useSimulated } from "@/lib/queries";
import { RealAssets } from "./real-assets";
import { useDrive, usePlaying, type Drive } from "@/lib/use-drive";
import { parseRho, useQueryState } from "@/lib/use-query-state";
import { Legend } from "../charts/figure";
import { LineChart, ticks } from "../charts/line-chart";
import { NumberRoll } from "../number-roll";
import { Bev, BevLegend } from "./bev";
import { DrivePath, Overlay, Picture, Stage } from "./camera-view";
import { BudgetSlider, MethodPicker } from "./controls";
import { FrameHead } from "./frame-head";
import { DataNotice, ErrorNote, Fact } from "./states";
import { ApiError } from "@/lib/api";

const inTime = (v: number[]) => v.map((s, i) => [(i + 1) * WP_DT, s] as Pt);

function isMissing(error: unknown) {
  return error instanceof ApiError && error.status === 404;
}

export function Viewer({ id }: { id: string }) {
  const [params, set] = useQueryState();
  const method = params.get("method") ?? "apt";
  const rho = parseRho(params.get("rho"));
  const vanilla = method === "vanilla";
  const frame = useFrame(id);
  const base = usePrediction(id, "vanilla", 1);
  const pred = usePrediction(id, method, vanilla ? 1 : rho);
  const methods = useCollection("methods");
  const simulated = useSimulated();
  const [prompt, setPrompt] = useState<"target" | "command">("target");
  const [hover, setHover] = useState<number | null>(null);
  const stage = useRef<HTMLDivElement>(null);
  const drive = useDrive();
  const playing = usePlaying(drive);
  /** Starts the drive on every view at once. From the map, bring the camera on screen first. */
  const start = () => {
    const r = stage.current!.getBoundingClientRect();
    const shown = Math.min(r.bottom, window.innerHeight) - Math.max(r.top, 0);
    const away = shown < r.height * 0.75;
    if (away) stage.current!.scrollIntoView({ block: r.top < 0 ? "start" : "end" });
    drive.play(away ? 500 : 0);
  };
  const on = { blocks: params.get("blocks") !== "0", path: params.get("path") === "1", crop: params.get("crop") !== "0" };
  const name = METHODS[method]?.short ?? method;
  const color = methodColor(method);
  const extent = useMemo(
    () => frame.data && base.data && fit([frame.data.route_points.slice(0, 20), base.data.path, base.data.speed_wps], 0.86),
    [frame.data, base.data],
  );

  const play = useMemo(() => pred.data && { drive, ...driveOn(pred.data.path, pred.data.speed_wps) }, [pred.data, drive]);

  if (frame.error) {
    return (
      <>
        <DataNotice />
        <div className="wrap-app py-12"><ErrorNote error={frame.error} retry={frame.refetch} /></div>
      </>
    );
  }
  const f = frame.data;
  const p = pred.data;
  const b = base.data;
  const speeds = p && b ? { now: impliedSpeed(p.speed_wps), base: impliedSpeed(b.speed_wps) } : null;
  const predMissing = isMissing(pred.error) || isMissing(base.error);
  const layers: { label: string; on: boolean; toggle: Record<string, string | null> }[] = [
    { label: "Token blocks", on: on.blocks, toggle: { blocks: on.blocks ? "0" : null } },
    { label: "Planned path", on: on.path, toggle: { path: on.path ? null : "1" } },
    { label: "Cropped rows", on: on.crop, toggle: { crop: on.crop ? "0" : null } },
  ];

  return (
    <>
      <DataNotice />
      <div className="wrap-app pb-20">
        <FrameHead id={id} tab="frame" frame={f} />
        {predMissing && (
          <div className="panel mt-4 p-5" role="status">
            <p className="text-ui font-semibold">Prediction and intervention outputs are unavailable for this replay frame.</p>
            <p className="mt-1 text-ui text-ink-2">This integration includes the real 40-frame assets and M2 overlays, but no matching precomputed model predictions/interventions for this frame selection. The original image, both 448x448 tiles, and M2 SVG overlays remain available below.</p>
          </div>
        )}
        <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_20rem] lg:gap-8">
          <div>
            <div ref={stage} className="scroll-mt-20 scroll-mb-4" data-testid="stage" data-playing={playing}>
              <Stage>
                {f && <Picture frame={{ ...f, k: curvatureOf(f.route_points) }} src={f.image_url} simulated={simulated} play={play} alt={`Camera frame: ${f.gt_commentary || f.scenario || f.id}`} />}
                {p && (
                  // The blocks belong to the first frame, so they step aside while the car moves.
                  <div className={`transition-opacity duration-200 ${playing ? "opacity-0" : ""}`}>
                    <Overlay mask={on.blocks ? p.merged_mask : null} showCrop={on.crop} path={on.path ? p.path : null} color={color} hover={hover} onHover={setHover} />
                  </div>
                )}
                {play && playing && <DrivePath play={play} moving={simulated} color={color} />}
                {f && p && play && extent && playing && (
                  <>
                    <Speedo drive={drive} stops={play.stops} />
                    <div className="absolute top-[3%] right-[1.5%] w-[20%] sm:w-[17%]"><Bev inset className="shadow-raised outline-1 outline-ink/25" extent={extent} plan={p} color={color} name={name} base={vanilla ? null : b} route={f.route_points} drive={drive} /></div>
                  </>
                )}
              </Stage>
            </div>
            <div className="mt-3 flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
              {!predMissing ? (
                <div className="flex flex-wrap items-center gap-3">
                  <button type="button" className="btn btn-primary min-w-[7.5rem]" disabled={!p} onClick={() => (playing ? drive.stop() : start())}>
                    {playing ? <Square className="mb-0.5 size-4" aria-hidden /> : <Play className="mb-0.5 size-4" aria-hidden />}
                    {playing ? "Stop" : "Drive it"}
                  </button>
                  <div role="group" aria-label="Layers" className="seg">
                    {layers.map((l) => <button key={l.label} type="button" aria-pressed={l.on} onClick={() => set(l.toggle)}>{l.label}</button>)}
                  </div>
                </div>
              ) : (
                <p className="text-ui text-ink-2">Path/token overlay layers are unavailable because no prediction data exists for this frame.</p>
              )}
              <div className="text-ui text-ink-2">{!predMissing && (playing ? <p>{simulated ? "An illustration of the plan, in real time" : "The plan on the first frame, in real time"}</p> : p && on.blocks && <MaskKey mask={p.merged_mask} hover={hover} how={METHODS[method]?.how} />)}</div>
            </div>
            {pred.error && !predMissing ? (
              <ErrorNote error={pred.error} retry={pred.refetch} />
            ) : predMissing ? (
              <dl className="mt-6 grid grid-cols-2 gap-x-6 gap-y-4 border-t border-line pt-5 sm:grid-cols-3 xl:grid-cols-6" data-testid="numbers">
                <Fact label="Path drift, mean"><span className="text-ui text-ink-2">Unavailable</span></Fact>
                <Fact label="Path drift, end"><span className="text-ui text-ink-2">Unavailable</span></Fact>
                <Fact label="Speed drift, mean"><span className="text-ui text-ink-2">Unavailable</span></Fact>
                <Fact label="Speed drift, end"><span className="text-ui text-ink-2">Unavailable</span></Fact>
                <Fact label="Time per frame"><span className="text-ui text-ink-2">Unavailable</span></Fact>
                <Fact label="Realised rho">{p ? <NumberRoll value={p.rho_realized} digits={3} /> : <span className="text-ui text-ink-2">Unavailable</span>}</Fact>
              </dl>
            ) : (
              <dl className="mt-6 grid grid-cols-2 gap-x-6 gap-y-4 border-t border-line pt-5 sm:grid-cols-3 xl:grid-cols-6" data-testid="numbers">
                <Fact label="Path drift, mean">{p && <NumberRoll value={p.drift_vs_vanilla.ade_p} digits={2} unit="m" />}</Fact>
                <Fact label="Path drift, end">{p && <NumberRoll value={p.drift_vs_vanilla.fde_p} digits={2} unit="m" />}</Fact>
                <Fact label="Speed drift, mean">{p && <NumberRoll value={p.drift_vs_vanilla.ade_w} digits={2} unit="m" />}</Fact>
                <Fact label="Speed drift, end">{p && <NumberRoll value={p.drift_vs_vanilla.fde_w} digits={2} unit="m" />}</Fact>
                <Fact label="Time per frame">{p && <NumberRoll value={p.ms_per_frame} unit="ms" />}</Fact>
                <Fact label="Realised rho">{p && <NumberRoll value={p.rho_realized} digits={3} />}</Fact>
              </dl>
            )}
          </div>

          <aside aria-label="Method and budget" className="flex flex-col gap-5">
            <div>
              <p className="text-ui text-ink-2">Image tokens the language model reads</p>
              <p className="mt-1 flex items-baseline gap-2" data-testid="tokens">
                {p ? <NumberRoll value={p.n_tokens_llm} className="text-headline font-bold" /> : predMissing ? <span className="text-ui text-ink-2">Unavailable</span> : <span className="skeleton h-10 w-24" />}
                <span className="num text-ink-2">of {TOTAL_TOKENS}</span>
              </p>
            </div>
            <MethodPicker methods={methods.data} value={method} onChange={(m) => set({ method: m })} disabled={predMissing} />
            <div>
              <p className="text-ui font-semibold">Budget rho{vanilla && <span className="font-normal text-ink-2">: vanilla keeps everything</span>}</p>
              <BudgetSlider rho={rho} onChange={(r) => set({ rho: String(r) })} disabled={vanilla || predMissing} />
              {predMissing && <p className="mt-2 text-ui text-ink-2">No precomputed prediction exists for this frame selection, so method/budget do not produce path/commentary outputs here.</p>}
            </div>
          </aside>
        </div>

        <div className="mt-12 grid gap-10 md:grid-cols-2 xl:grid-cols-[20rem_minmax(0,1fr)_minmax(0,1fr)]">
          <section aria-labelledby="above">
            <h2 id="above" className="mb-3 text-title font-semibold">The plan from above</h2>
            {predMissing ? (
              <div className="panel p-5 text-ui text-ink-2">No precomputed path/waypoint prediction is available for this frame. Use the real camera image and M2 overlays above.</div>
            ) : f && p && extent ? (
              <>
                <Bev extent={extent} plan={p} color={color} name={name} base={vanilla ? null : b} route={f.route_points} targets={f.target_points} playable drive={drive} onPlay={start} />
                <div className="mt-3"><BevLegend color={color} name={name} baseName={vanilla ? undefined : "Vanilla"} route /></div>
              </>
            ) : (
              <div className="skeleton aspect-[.86]" />
            )}
          </section>

          <section aria-labelledby="speed">
            <h2 id="speed" className="mb-3 text-title font-semibold">How fast it plans to go</h2>
            {predMissing ? (
              <div className="panel p-5 text-ui text-ink-2">No precomputed speed plan is available for this frame.</div>
            ) : speeds ? (
              <>
                <LineChart
                  label={`Planned speed over the next 2.5 seconds, ${name}${vanilla ? "" : " and vanilla"}`}
                  series={[
                    ...(vanilla ? [] : [{ id: "vanilla", name: "Vanilla", color: "var(--c-ink)", dash: true, points: inTime(speeds.base) }]),
                    { id: "plan", name, color, points: inTime(speeds.now) },
                  ]}
                  xTicks={[0.5, 1, 1.5, 2, 2.5]}
                  xDomain={[0, 2.5]}
                  xLabel="Seconds from now"
                  xFormat={(v) => String(v)}
                  yTicks={ticks(Math.max(4, ...speeds.now, ...speeds.base))}
                  yLabel="m/s"
                  yFormat={(v) => v.toFixed(1)}
                  height={290}
                  markers={false}
                />
                <div className="mt-3">
                  <Legend items={[...(vanilla ? [] : [{ name: "Vanilla", color: "var(--c-ink)", dash: true }]), { name, color }]} />
                </div>
              </>
            ) : (
              <div className="skeleton h-[290px]" />
            )}
          </section>

          <section aria-labelledby="words" className="md:col-span-2 xl:col-span-1">
            <h2 id="words" className="mb-3 text-title font-semibold">What it&apos;s asked and what it says</h2>
            <div role="group" aria-label="Navigation in the prompt" className="seg">
              <button type="button" aria-pressed={prompt === "target"} onClick={() => setPrompt("target")}>Target points</button>
              <button type="button" aria-pressed={prompt === "command"} onClick={() => setPrompt("command")}>Command</button>
            </div>
            <dl className="mt-5 grid gap-5">
              <div>
                <dt className="text-ui text-ink-2">Prompt</dt>
                <dd className="mt-1 min-h-[4.5rem] [overflow-wrap:anywhere]">{f && promptText(f, prompt)}</dd>
              </div>
              <div>
                <dt className="text-ui text-ink-2">{name} says</dt>
                <dd className="mt-1 grid min-h-12 font-semibold">
                  {predMissing ? <span className="text-ui font-normal text-ink-2">No precomputed commentary is available for this frame.</span> : <AnimatePresence initial={false}>
                    {p && (
                      <motion.span key={p.commentary} className="col-start-1 row-start-1" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.15 }}>
                        {p.commentary}
                      </motion.span>
                    )}
                  </AnimatePresence>}
                </dd>
              </div>
              <div>
                <dt className="text-ui text-ink-2">Reference answer</dt>
                <dd className="mt-1">{f && <>{f.gt_commentary || <span className="text-ink-2">Not available in this manifest.</span>} {f.label ? <span className="text-ink-2">({(LABELS[f.label] ?? f.label).toLowerCase()})</span> : null}</>}</dd>
              </div>
            </dl>
          </section>
        </div>
        {f && <RealAssets frame={f} />}
      </div>
    </>
  );
}

/** Time and speed, written straight to the page so the drive never re-renders it. */
function Speedo({ drive, stops }: { drive: Drive; stops: readonly Pt[] }) {
  const time = useRef<HTMLSpanElement>(null);
  const speed = useRef<HTMLSpanElement>(null);
  useEffect(
    () =>
      drive.onTick((t) => {
        time.current!.textContent = t.toFixed(1);
        speed.current!.textContent = poseAt(stops, t).speed.toFixed(1);
      }),
    [drive, stops],
  );
  return (
    <p className="num absolute top-[3%] left-[1.5%] flex gap-4 rounded-control bg-surface px-3 pt-2 pb-1.5 text-ui font-semibold shadow-raised" aria-hidden>
      <span><span ref={time} className="inline-block min-w-[1.5rem]" /> s</span>
      <span><span ref={speed} className="inline-block min-w-[1.5rem] text-right" /> m/s</span>
    </p>
  );
}

/** Explains the marks on the picture; with a block under the pointer, that block. */
function MaskKey({ mask, hover, how = "" }: { mask: boolean[] | null; hover: number | null; how?: string }) {
  if (!mask) return <p className="max-w-[46ch]">{how.split(". ").slice(1).join(". ")}</p>;
  if (hover !== null) return <p>{mask[hover] ? "This block is merged: 1 token" : "This block is split: 4 tokens"}</p>;
  return (
    <ul className="flex flex-wrap items-center gap-x-4">
      <li className="flex items-center gap-1.5">
        <svg width="16" height="16" className="mb-0.5" aria-hidden><path d="M.75.75H15.25V15.25H.75ZM8 .75V15.25M.75 8H15.25" fill="none" stroke="currentColor" strokeWidth="1.5" /></svg>
        Split, 4 tokens
      </li>
      <li className="flex items-center gap-1.5">
        <svg width="16" height="16" className="mb-0.5 text-ink" aria-hidden><rect width="16" height="16" fill="currentColor" opacity=".7" /><path d="M-2 10L10 -2M2 18L18 2" stroke="var(--c-bg)" strokeWidth="1.5" /></svg>
        Merged, 1 token
      </li>
    </ul>
  );
}
