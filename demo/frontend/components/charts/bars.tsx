"use client";

import { motion } from "motion/react";

export type BarRow = { id: string; name: string; value: number; color?: string; ci?: [number, number]; text?: string };

/** Horizontal bars from zero. The value sits at the end of its bar, so no axis is needed. */
export function Bars({ rows, max, format, reference, nameWidth = "9.5rem" }: { rows: BarRow[]; max: number; format: (v: number) => string; reference?: { at: number; label: string }; nameWidth?: string }) {
  const pc = (v: number) => `${Math.max(0, Math.min(1, v / max)) * 100}%`;
  return (
    <div className="num grid gap-y-2.5 text-ui" style={{ gridTemplateColumns: `minmax(0, ${nameWidth}) minmax(0, 1fr)` }}>
      {rows.map((r) => (
        <div key={r.id} className="col-span-2 grid grid-cols-subgrid items-center gap-x-4" title={`${r.name}: ${format(r.value)}${r.ci ? ` (95% CI ${format(r.ci[0])} to ${format(r.ci[1])})` : ""}`}>
          <span className="leading-tight">{r.name}</span>
          <div className="relative mr-20 h-5">
            <motion.div className="absolute inset-y-0 left-0 rounded-r-[4px]" style={{ background: r.color ?? "var(--c-accent)" }} initial={false} animate={{ width: pc(r.value) }} transition={{ duration: 0.3, ease: [0.77, 0, 0.175, 1] }} />
            {reference && <div className="absolute -inset-y-1.5 w-px bg-ink" style={{ left: pc(reference.at) }} />}
            {r.ci && (
              <div className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-ink before:absolute before:-top-1 before:left-0 before:h-2.5 before:w-0.5 before:bg-ink after:absolute after:-top-1 after:right-0 after:h-2.5 after:w-0.5 after:bg-ink" style={{ left: pc(r.ci[0]), right: `calc(100% - ${pc(r.ci[1])})` }} />
            )}
            <motion.span className="absolute top-1/2 -translate-y-[45%] pl-2 font-semibold whitespace-nowrap" initial={false} animate={{ left: pc(Math.max(r.value, r.ci?.[1] ?? 0)) }} transition={{ duration: 0.3, ease: [0.77, 0, 0.175, 1] }}>
              {r.text ?? format(r.value)}
            </motion.span>
          </div>
        </div>
      ))}
      {reference && <><span /><p className="relative mr-20 h-5 text-caption text-ink-2"><span className="absolute -translate-x-1/2 whitespace-nowrap" style={{ left: pc(reference.at) }}>{reference.label}</span></p></>}
    </div>
  );
}
