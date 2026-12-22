"use client";

import { AnimatePresence, motion } from "motion/react";
import { useMemo, useState, type ReactNode } from "react";
import type { Intervention } from "@/lib/api";
import { OPS } from "@/lib/content";
import { diffWords, fit, promptAfter, type Piece } from "@/lib/frame-view";
import { curvatureOf } from "@/lib/geometry";
import { useFrame, useInterventions, usePrediction, useSimulated } from "@/lib/queries";
import { useQueryState } from "@/lib/use-query-state";
import { NumberRoll } from "../number-roll";
import { Bev } from "./bev";
import { Picture, Stage, type Corruption } from "./camera-view";
import { FrameHead } from "./frame-head";
import { DataNotice, ErrorNote, Fact } from "./states";

const GROUPS = ["Camera", "Prompt", "Commentary"] as const;
const COLOR = "var(--c-accent)";

export function Lab({ id }: { id: string }) {
  const [params, set] = useQueryState();
  const frame = useFrame(id);
  const base = usePrediction(id, "vanilla", 1);
  const list = useInterventions(id);
  const simulated = useSimulated();
  const ops = useMemo(() => {
    const m = new Map<string, Intervention[]>();
    list.data?.forEach((i) => m.set(i.op, [...(m.get(i.op) ?? []), i]));
    return m;
  }, [list.data]);
  const asked = params.get("op") ?? "CAM_BLANK";
  const op = ops.size && !ops.has(asked) ? [...ops.keys()][0] : asked;
  const runs = ops.get(op);
  const run = runs?.find((r) => r.mode === params.get("mode")) ?? runs?.find((r) => r.mode === "regen") ?? runs?.[0];
  const f = frame.data;
  const b = base.data;
  const info = OPS[op];
  const extent = useMemo(
    () => (f && b ? fit([f.route_points.slice(0, 20), b.path, b.speed_wps, ...(run?.path && run.speed_wps ? [run.path, run.speed_wps] : [])], 1.05) : null),
    [f, b, run],
  );

  const failure = frame.error ?? list.error ?? base.error;
  if (failure) {
    const retry = () => [frame, list, base].forEach((q) => q.refetch());
    return (
      <>
        <DataNotice />
        <div className="wrap-app pb-20">
          <FrameHead id={id} tab="lab" frame={frame.data} />
          <div className="mt-6 panel max-w-2xl p-6">
            <h2 className="text-title font-semibold">Intervention data unavailable for this replay frame</h2>
            <p className="mt-2 text-ui text-ink-2">This real frame is available, but no precomputed intervention/prediction records exist for this selection. The demo still supports real frame browsing and M2 overlay inspection on the Frame page.</p>
            <div className="mt-4"><ErrorNote error={failure} retry={retry} /></div>
          </div>
        </div>
      </>
    );
  }
  const camera = info?.group === "Camera";
  const prompt = f && run ? promptAfter(op, run.input_change, f) : null;
  const picture = (corruption?: Corruption) =>
    f && <Picture frame={{ ...f, k: curvatureOf(f.route_points) }} src={f.image_url} simulated={simulated} corruption={corruption} alt={corruption ? "The changed camera image" : `Camera frame: ${f.gt_commentary}`} />;

  return (
    <>
      <DataNotice />
      <div className="wrap-app pb-20">
        <FrameHead id={id} tab="lab" frame={f} />
        <div className="grid gap-8 lg:grid-cols-[11.5rem_minmax(0,1fr)_minmax(0,24rem)] lg:gap-10">
          <div className="grid content-start gap-5 sm:max-lg:grid-cols-3">
            {GROUPS.map((g) => (
              <div key={g} role="group" aria-label={g}>
                <p className="mb-1 text-ui text-ink-2">{g}</p>
                {Object.entries(OPS).filter(([, o]) => o.group === g).map(([key, o]) => (
                  <button
                    key={key}
                    type="button"
                    aria-pressed={key === op}
                    disabled={ops.size > 0 && !ops.has(key)}
                    onClick={() => set({ op: key, mode: null })}
                    className={`-mx-3 flex min-h-11 w-[calc(100%+1.5rem)] items-center gap-3 rounded-control px-3 pt-0.5 text-left font-medium disabled:text-ink-3 ${key === op ? "bg-fill-2" : "hover:bg-fill"}`}
                  >
                    <span className={`mb-0.5 size-3 rounded-patch ${key === op ? "bg-accent" : "bg-fill-2"}`} aria-hidden />
                    {o.name}
                  </button>
                ))}
              </div>
            ))}
          </div>

          <section aria-labelledby="change">
            <h2 id="change" className="text-title font-semibold">What we changed</h2>
            <p className="mt-1 mb-4 min-h-10 text-ui text-ink-2" data-testid="means">{info?.means}</p>
            {!f || !b || !run ? (
              <div className="skeleton aspect-[2/1]" />
            ) : camera ? (
              <BeforeAfter before={picture()} after={picture(op as Corruption)} />
            ) : (
              <>
                <Stage>{picture()}</Stage>
                <div className="mt-5 min-h-24">
                  <p className="mb-1 text-ui text-ink-2">{prompt ? "Prompt" : "Commentary fed back to the model"}</p>
                  <Diff pieces={prompt ? diffWords(...prompt) : run.commentary_after ? diffWords(b.commentary, run.commentary_after) : [{ text: run.input_change, kind: "same" }]} />
                  {!prompt && run.commentary_after === b.commentary && <p className="mt-1 text-ui text-ink-2">No words changed on this frame.</p>}
                </div>
              </>
            )}
            {run && runs!.length > 1 && (
              <div className="mt-6 flex flex-wrap items-center gap-x-4 gap-y-2">
                <div role="group" aria-label="Commentary" className="seg">
                  <button type="button" aria-pressed={run.mode === "regen"} onClick={() => set({ mode: "regen" })}>New words</button>
                  <button type="button" aria-pressed={run.mode === "held"} onClick={() => set({ mode: "held" })}>Same words</button>
                </div>
                <p className="text-ui text-ink-2">
                  {run.mode === "regen" ? "The model writes a new commentary for the changed input." : "The original commentary is held, so only the input differs."}
                </p>
              </div>
            )}
          </section>

          <section aria-labelledby="effect">
            <h2 id="effect" className="text-title font-semibold">How far the plan moved</h2>
            {run?.skipped ? (
              <p className="mt-3 text-ink-2">Skipped on this frame: {run.skipped}</p>
            ) : b && run?.path && run.speed_wps && extent ? (
              <>
                <dl className="mt-3 mb-4 flex gap-10" data-testid="drift">
                  <Fact label="Path, mean"><NumberRoll value={run.ade_p ?? 0} digits={2} unit="m" /></Fact>
                  <Fact label="Speed plan, mean"><NumberRoll value={run.ade_w ?? 0} digits={2} unit="m" /></Fact>
                </dl>
                <Bev extent={extent} plan={{ path: run.path, speed_wps: run.speed_wps }} base={b} baseName="Before" color={COLOR} name={info?.name ?? op} playable />
                <ul className="mt-3 flex gap-5 text-ui text-ink-2">
                  <li className="flex items-center gap-1.5"><svg width="20" height="8" aria-hidden><path d="M1 4H19" stroke="var(--c-ink)" strokeWidth="2" strokeDasharray="5 3" /></svg>Before</li>
                  <li className="flex items-center gap-1.5"><svg width="20" height="8" aria-hidden><path d="M1 4H19" stroke={COLOR} strokeWidth="3" /></svg>After</li>
                </ul>
                {run.mode === "regen" && run.commentary_after && (
                  <dl className="mt-5 grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 border-t border-line pt-4 text-ui">
                    <dt className="text-ink-2">Said</dt>
                    <dd>{b.commentary}</dd>
                    <dt className="text-ink-2">Now says</dt>
                    <dd className="grid font-semibold">
                      <AnimatePresence initial={false}>
                        <motion.span key={run.commentary_after} className="col-start-1 row-start-1" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.15 }}>
                          {run.commentary_after}
                        </motion.span>
                      </AnimatePresence>
                    </dd>
                  </dl>
                )}
              </>
            ) : (
              <div className="skeleton mt-3 aspect-[1.05]" />
            )}
          </section>
        </div>
      </div>
    </>
  );
}

function Diff({ pieces }: { pieces: Piece[] }) {
  return (
    <p className="[overflow-wrap:anywhere]" data-testid="diff">
      {pieces.map((p, i) => (
        <span key={i}>
          {i > 0 && " "}
          {p.kind === "same" ? (
            p.text
          ) : p.kind === "gone" ? (
            <del className="rounded-patch bg-bad/10 px-1 text-bad"><span className="sr-only">removed: </span>{p.text}</del>
          ) : (
            <ins className="rounded-patch bg-good/10 px-1 font-semibold text-good underline-offset-4"><span className="sr-only">added: </span>{p.text}</ins>
          )}
        </span>
      ))}
    </p>
  );
}

const TAG = "pointer-events-none absolute top-3 rounded-patch bg-[#0b1016]/75 px-2 pt-1 pb-0.5 text-caption font-semibold text-[#fff]";

/** Drag to wipe between the two images. The control is a native range input, so arrow keys and touch work too. */
function BeforeAfter({ before, after }: { before: ReactNode; after: ReactNode }) {
  const [at, setAt] = useState(50);
  return (
    <Stage className="has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-accent-text">
      {before}
      <div className="absolute inset-0" style={{ clipPath: `inset(0 0 0 ${at}%)` }}>{after}</div>
      <div className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-[#fff] shadow-[0_0_0_1px_rgb(12_18_28/.4)]" style={{ left: `${at}%` }} aria-hidden>
        <span className="absolute top-1/2 left-1/2 size-6 -translate-1/2 rounded-[5px] bg-accent shadow-[0_0_0_2px_#fff]" />
      </div>
      <span className={`${TAG} left-3`} aria-hidden>Before</span>
      <span className={`${TAG} right-3`} aria-hidden>After</span>
      <input type="range" min={0} max={100} value={at} onChange={(e) => setAt(Number(e.target.value))} aria-label="Divider between before and after" className="absolute inset-0 size-full cursor-ew-resize opacity-0" />
    </Stage>
  );
}
