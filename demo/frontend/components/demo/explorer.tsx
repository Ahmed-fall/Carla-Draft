"use client";

import { Search } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import Link from "next/link";
import type { FrameSummary } from "@/lib/api";
import { COMMANDS, LABELS, words } from "@/lib/content";
import { useCollection, useSimulated } from "@/lib/queries";
import { useQueryState } from "@/lib/use-query-state";
import { Picture, Stage } from "./camera-view";
import { DataNotice, ErrorNote } from "./states";

/** The list carries no route, so the drawn road bends the way the command says. */
const BEND: Record<number, number> = { 1: -0.0626, 2: 0.0626, 4: 0.0042, 5: -0.0079, 6: 0.0079 };
const KEYS = ["q", "command", "scenario", "label"] as const;
const FIELD = "min-h-11 rounded-control bg-surface px-3 pt-0.5 text-body shadow-[0_0_0_1px_var(--color-line)]";
const GRID = "grid grid-cols-[repeat(auto-fill,minmax(min(100%,17rem),1fr))] gap-x-5 gap-y-8";

export function Explorer() {
  const [params, set] = useQueryState();
  const { data, error, refetch } = useCollection("frames");
  const simulated = useSimulated();
  const [q, command, scenario, label] = KEYS.map((k) => params.get(k) ?? "");
  const needle = q.trim().toLowerCase();
  const shown = data?.filter(
    (f) =>
      (!command || f.command === Number(command)) &&
      (!scenario || f.scenario === scenario) &&
      (!label || f.label === label) &&
      (!needle || `${f.id} ${words(f.scenario)} ${COMMANDS[f.command]} ${LABELS[f.label]}`.toLowerCase().includes(needle)),
  );
  const uniq = <K extends keyof FrameSummary>(k: K) => [...new Set(data?.map((f) => f[k]))].sort();
  const clear = () => set(Object.fromEntries(KEYS.map((k) => [k, null])));

  return (
    <>
      <DataNotice />
      <div className="wrap-app pb-20">
        <div className="flex flex-wrap items-end justify-between gap-x-10 gap-y-4 pt-8 pb-6">
          <div>
            <h1 className="text-headline font-bold">Pick a frame</h1>
            <p className="mt-2 text-ink-2">Each one is a single moment the model had to plan for.</p>
          </div>
          <p className="num text-ui text-ink-2" role="status">
            {shown && data && (shown.length === data.length ? `${data.length} frames` : `${shown.length} of ${data.length} frames`)}
          </p>
        </div>
        <div className="grid grid-cols-2 gap-3 pb-6 lg:grid-cols-[1.4fr_1fr_1fr_1fr]" role="search">
          <label className={`${FIELD} col-span-2 flex items-center gap-2 focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-accent-text lg:col-span-1`}>
            <Search className="mb-0.5 size-4 shrink-0 text-ink-2" aria-hidden />
            <span className="sr-only">Search frames</span>
            <input type="search" value={q} onChange={(e) => set({ q: e.target.value })} placeholder="Search town, route or scenario" className="h-11 w-full bg-transparent outline-none placeholder:text-ink-2" />
          </label>
          <select aria-label="Command" value={command} onChange={(e) => set({ command: e.target.value })} className={FIELD}>
            <option value="">Any command</option>
            {uniq("command").map((c) => <option key={c} value={c}>{COMMANDS[c as number]}</option>)}
          </select>
          <select aria-label="Decision" value={label} onChange={(e) => set({ label: e.target.value })} className={FIELD}>
            <option value="">Any decision</option>
            {uniq("label").map((l) => <option key={l} value={l}>{LABELS[l] ?? l}</option>)}
          </select>
          <select aria-label="Scenario" value={scenario} onChange={(e) => set({ scenario: e.target.value })} className={`${FIELD} max-lg:col-span-2`}>
            <option value="">Any scenario</option>
            {uniq("scenario").map((s) => <option key={s} value={s}>{words(s as string)}</option>)}
          </select>
        </div>

        {error ? (
          <ErrorNote error={error} retry={refetch} />
        ) : !shown ? (
          <ul className={GRID} aria-label="Loading frames">
            {Array.from({ length: 12 }, (_, i) => (
              <li key={i}>
                <div className="skeleton aspect-[2/1]" />
                <div className="skeleton mt-3 h-5 w-2/3" />
                <div className="skeleton mt-2 h-4 w-1/2" />
              </li>
            ))}
          </ul>
        ) : shown.length === 0 ? (
          <div className="py-16">
            <h2 className="text-title font-semibold">No frame matches those filters</h2>
            <p className="mt-2 text-ink-2">Try fewer filters, or a shorter search.</p>
            <button type="button" className="btn btn-primary mt-5" onClick={clear}>Clear filters</button>
          </div>
        ) : (
          <ul className={GRID}>
            <AnimatePresence mode="popLayout" initial={false}>
              {shown.map((f) => (
                <motion.li
                  key={f.id}
                  layout="position"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.22, ease: [0.77, 0, 0.175, 1] }}
                >
                  <Link href={`/frame/${encodeURIComponent(f.id)}?method=apt&rho=0.5`} className="group block rounded-panel">
                    <Stage>
                      <Picture frame={{ ...f, k: BEND[f.command] ?? 0 }} src={f.thumb_url} simulated={simulated} width={560} alt="" />
                      <SplitLines />
                    </Stage>
                    <span className="mt-3 flex items-baseline justify-between gap-3">
                      <span className="font-semibold">{words(f.scenario)}</span>
                      <span className="num shrink-0 text-ui text-ink-2">{f.speed.toFixed(1)} m/s</span>
                    </span>
                    <span className="block text-ui text-ink-2">{COMMANDS[f.command]}, {(LABELS[f.label] ?? f.label).toLowerCase()}</span>
                  </Link>
                </motion.li>
              ))}
            </AnimatePresence>
          </ul>
        )}
      </div>
    </>
  );
}

/** Pointing at a card splits its picture, coarse at the edges and fine in the middle: what the demo is about to do to it. */
function SplitLines() {
  return (
    <svg viewBox="0 0 16 8" className="pointer-events-none absolute inset-0 size-full opacity-0 group-hover:opacity-100 group-focus-visible:opacity-100" aria-hidden fill="none">
      <path d="M4 0V8M8 0V8M12 0V8M0 4H16M6 2V6M10 2V6M4 2H12M4 6H12" stroke="#fff" strokeOpacity=".75" strokeWidth=".05" />
      <path d="M7 3V5M9 3V5M6 3H10M6 5H10" stroke="var(--c-accent)" strokeWidth=".08" />
    </svg>
  );
}
