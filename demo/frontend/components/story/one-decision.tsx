"use client";

import { Play } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { FRAME_MS, STAGES } from "@/lib/content";
import { useStill } from "@/lib/use-dark";
import { useOnceInView } from "@/lib/use-in-view-once";
import { NumberRoll } from "../number-roll";
import { Slider } from "../slider";
import { CarTop } from "./car-top";

const FILL: Record<string, string> = {
  vit: "var(--c-accent)", prefill: "color-mix(in oklab, var(--c-ink) 45%, var(--c-bg))", decode: "color-mix(in oklab, var(--c-ink) 78%, var(--c-bg))",
  action: "color-mix(in oklab, var(--c-ink) 45%, var(--c-bg))", other: "color-mix(in oklab, var(--c-ink) 25%, var(--c-bg))",
};
const ROAD_M = 80;

/** One decision, played at its real speed. The road below is what the car covers while it waits. */
export function OneDecision() {
  const [kmh, setKmh] = useState(50);
  const [hover, setHover] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const still = useStill();
  const head = useRef<HTMLDivElement>(null);
  const car = useRef<HTMLDivElement>(null);
  const clock = useRef<HTMLSpanElement>(null);
  const anim = useRef(0);
  const metres = (kmh / 3.6) * (FRAME_MS / 1000);

  const place = (t: number, m: number) => {
    head.current!.style.transform = `translateX(${t * 100}%)`;
    car.current!.style.transform = `translateX(${((t * m) / ROAD_M) * 100}%)`;
    clock.current!.textContent = ((t * FRAME_MS) / 1000).toFixed(2);
  };
  useEffect(() => {
    if (!running) place(1, metres);
  }, [metres, running]);
  useEffect(() => () => cancelAnimationFrame(anim.current), []);

  const run = () => {
    if (still) return;
    cancelAnimationFrame(anim.current);
    setRunning(true);
    const t0 = performance.now();
    const tick = (now: number) => {
      const t = Math.min(1, Math.max(0, now - t0) / FRAME_MS);
      place(t, metres);
      if (t < 1) anim.current = requestAnimationFrame(tick);
      else setRunning(false);
    };
    anim.current = requestAnimationFrame(tick);
  };
  const ref = useOnceInView<HTMLDivElement>(run);
  const active = STAGES.find((s) => s.id === hover);

  return (
    <section className="wrap py-24 md:py-32" aria-labelledby="cost">
      <div className="grid gap-6 md:grid-cols-[1.25fr_1fr] md:items-end md:gap-16">
        <h2 id="cost" className="text-headline font-bold">One decision takes 2.28 seconds. Seeing is 8% of it.</h2>
        <p className="max-w-[52ch] text-ink-2">
          SimLingo describes the scene in words before it plans. Each new word rereads all 512 image tokens, so the image keeps costing time long after
          the vision encoder is done with it.
        </p>
      </div>

      <div ref={ref} className="mt-12">
        <div className="mb-3 flex min-h-11 items-center justify-between gap-4">
          <p className="text-ui" aria-live="polite">
            {active ? (
              <><span className="font-semibold">{active.name}</span> <span className="text-ink-2"><span className="num">{active.ms.toLocaleString("en-US")}</span> ms. {active.note}.</span></>
            ) : (
              <span className="text-ink-2">GPU time for one frame. Point at a stage.</span>
            )}
          </p>
          <button type="button" onClick={run} disabled={running} className="btn btn-quiet shrink-0">
            <Play className="mb-0.5 size-4" strokeWidth={2} aria-hidden />
            {running ? "Running…" : "Run it again"}
          </button>
        </div>
        <div className="relative overflow-hidden">
          <ul className="flex h-20 gap-0.5 md:h-24">
            {STAGES.map((s) => (
              <li key={s.id} style={{ flexGrow: s.ms }} className="min-w-1 basis-0">
                <button
                  type="button"
                  aria-label={`${s.name}: ${s.ms} milliseconds. ${s.note}.`}
                  onPointerEnter={() => setHover(s.id)}
                  onPointerLeave={() => setHover(null)}
                  onFocus={() => setHover(s.id)}
                  onBlur={() => setHover(null)}
                  onClick={() => setHover(s.id)}
                  className="h-full w-full rounded-patch"
                  style={{ background: FILL[s.id], opacity: hover && hover !== s.id ? 0.45 : 1 }}
                />
              </li>
            ))}
          </ul>
          <div ref={head} className="pointer-events-none absolute inset-0" style={{ transform: "translateX(100%)" }}>
            <div className="absolute inset-y-0 left-0 w-0.5 bg-ink shadow-[0_0_0_2px_var(--c-bg)]" />
            <div className="absolute inset-0 bg-bg/60" />
          </div>
        </div>
        <div className="mt-2 flex justify-between text-caption text-ink-2" aria-hidden>
          <span>Vision encoder, 180 ms</span>
          <span className="hidden sm:inline">Writing the commentary, 1,875 ms</span>
          <span className="num"><span ref={clock}>2.28</span> s</span>
        </div>

        <div className="mt-14 grid gap-6 md:grid-cols-[1fr_18rem] md:items-end md:gap-12">
          <p className="text-title font-semibold">
            At {kmh} km/h the car has driven <NumberRoll value={metres} digits={1} unit="metres" className="text-accent-text" /> before the plan is ready.
          </p>
          <div>
            <div className="flex justify-between text-ui"><span className="font-semibold">Speed</span><span className="num text-ink-2">{kmh} km/h</span></div>
            <Slider label="Speed" value={kmh} min={20} max={120} step={5} onChange={setKmh} valueText={`${kmh} kilometres per hour`} />
          </div>
        </div>
        <div className="mt-4" aria-hidden>
          <div className="relative h-20 overflow-hidden rounded-control bg-[#626b75] dark:bg-[#2a323c]">
            <div className="absolute inset-x-0 top-1/2 h-0.5 -translate-y-1/2 bg-[repeating-linear-gradient(90deg,#f4f1e4_0_3.75%,transparent_3.75%_10%)] opacity-70" />
            <div ref={car} className="absolute inset-y-0 left-0 w-full">
              <CarTop className="absolute top-[56%] h-7 w-[max(5.4%,3rem)]" color="var(--c-accent)" />
            </div>
          </div>
          <div className="num mt-2 flex justify-between text-caption text-ink-2">
            {[0, 20, 40, 60, 80].map((m) => <span key={m}>{m} m</span>)}
          </div>
        </div>
        <p className="mt-6 text-caption text-ink-2">Vanilla SimLingo, mean of 10,000 frames, Tesla T4, FP16.</p>
      </div>
    </section>
  );
}
