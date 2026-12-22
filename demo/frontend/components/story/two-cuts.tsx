"use client";

import { motion } from "motion/react";
import { useState } from "react";
import { baseline, PRE_VIT } from "@/lib/content";
import { NumberRoll } from "../number-roll";

const RHO = [1, 0.7, 0.5, 0.35] as const;

function Bar({ label, now, full, unit, digits }: { label: string; now: number; full: number; unit: string; digits: number }) {
  const share = now / full;
  return (
    <div>
      <div className="flex items-baseline justify-between gap-4 text-ui">
        <span className="font-medium">{label}</span>
        <span className="text-ink-2"><NumberRoll value={now} digits={digits} unit={unit} /></span>
      </div>
      <div className="relative mt-2 h-6">
        <div className="absolute inset-0 rounded-patch bg-fill" style={{ width: "91%" }} />
        <motion.div
          className="absolute inset-y-0 left-0 w-[91%] origin-left rounded-patch bg-accent"
          initial={false}
          animate={{ scaleX: share }}
          transition={{ duration: 0.3, ease: [0.77, 0, 0.175, 1] }}
        />
        <div className="absolute -inset-y-1.5 left-[91%] w-0.5 bg-ink" />
      </div>
    </div>
  );
}

export function TwoCuts() {
  const [rho, setRho] = useState<number>(0.35);
  const pre = PRE_VIT.find((r) => r.rho === rho)!;
  const preFull = PRE_VIT[0];
  const llmFull = baseline("vanilla", 1)!;
  const llm = rho === 1 ? llmFull : baseline("lofi", rho)!;
  const pct = (a: number, b: number) => Math.round((a / b - 1) * 100);
  const sides = [
    {
      title: "Cut before the encoder",
      body: "Our patchifier works: the encoder sees fewer patches and gets much faster. But its untrained adapter hands the language model all 512 tokens again, so the whole frame doesn’t.",
      bars: [
        { label: "Vision encoder", now: pre.vit, full: preFull.vit, unit: "ms", digits: 1 },
        { label: "Whole frame", now: pre.total, full: preFull.total, unit: "ms", digits: 0 },
      ],
      change: pct(pre.total, preFull.total),
      drift: pre.drift,
      note: "M2, 100 frames, Tesla T4",
    },
    {
      title: "Cut what the language model reads",
      body: "Drop tokens after the encoder instead and every word gets cheaper. LoFi keeps the most informative ones, and the plan hardly moves.",
      bars: [
        { label: "Image tokens", now: llm.tokens, full: llmFull.tokens, unit: "tokens", digits: 0 },
        { label: "Whole frame", now: llm.s_per_frame, full: llmFull.s_per_frame, unit: "s", digits: 2 },
      ],
      change: pct(llm.s_per_frame, llmFull.s_per_frame),
      drift: llm.path_drift_m,
      note: "M4 with LoFi, 20 junction frames, 24 GB workstation",
    },
  ];
  return (
    <section className="wrap py-24 md:py-32" aria-labelledby="cuts">
      <div className="flex flex-col gap-8 md:flex-row md:items-end md:justify-between">
        <h2 id="cuts" className="max-w-[17ch] text-headline font-bold">Fewer patches alone don&apos;t make it faster.</h2>
        <div>
          <p id="keep" className="mb-2 text-ui font-semibold">Keep</p>
          <div role="group" aria-labelledby="keep" className="seg">
            {RHO.map((r) => <button key={r} type="button" aria-pressed={rho === r} onClick={() => setRho(r)} className="num">{Math.round(r * 100)}%</button>)}
          </div>
        </div>
      </div>
      <div className="mt-14 grid gap-16 md:grid-cols-2 md:gap-20">
        {sides.map((s) => (
          <div key={s.title}>
            <h3 className="text-title font-semibold">{s.title}</h3>
            <p className="mt-2 max-w-[48ch] text-ui text-ink-2 md:min-h-[4.2rem]">{s.body}</p>
            <div className="mt-7 grid gap-6">{s.bars.map((b) => <Bar key={b.label} {...b} />)}</div>
            <dl className="mt-8 flex gap-12">
              <div>
                <dd className="text-headline font-bold"><span aria-hidden>{s.change > 0 ? "+" : s.change < 0 ? "−" : ""}</span><span className="sr-only">{s.change < 0 ? "minus " : ""}</span><NumberRoll value={Math.abs(s.change)} />%</dd>
                <dt className="mt-1 text-ui text-ink-2">time per frame</dt>
              </div>
              <div>
                <dd className="text-headline font-bold"><NumberRoll value={s.drift} digits={2} unit="m" /></dd>
                <dt className="mt-1 text-ui text-ink-2">path drift</dt>
              </div>
            </dl>
            <p className="mt-6 text-caption text-ink-2">{s.note}</p>
          </div>
        ))}
      </div>
      <p className="mt-12 max-w-[70ch] text-ui text-ink-2">
        The black line is vanilla SimLingo on the same machine. The two sides ran on different hardware, so compare each bar with its own line, never
        across. Joining both cuts, with a trained adapter, is what comes next.
      </p>
    </section>
  );
}
