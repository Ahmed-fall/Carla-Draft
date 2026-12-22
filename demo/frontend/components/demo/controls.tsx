"use client";

import { METHODS, methodColor } from "@/lib/content";
import type { MethodInfo } from "@/lib/api";
import { RHOS } from "@/lib/use-query-state";
import { Slider } from "../slider";

const STOPS = [...RHOS].reverse(); // .35, .5, .7, left to right

/** Snaps to the three budgets that were precomputed. */
export function BudgetSlider({ rho, onChange, disabled }: { rho: number; onChange: (rho: number) => void; disabled?: boolean }) {
  const i = STOPS.indexOf(rho as (typeof STOPS)[number]);
  return (
    <div className={disabled ? "pointer-events-none opacity-50" : ""} inert={disabled || undefined}>
      <div className="px-3"><Slider label="Token budget" value={i} min={0} max={2} step={1} stops={[0, 1, 2]} onChange={(v) => onChange(STOPS[v])} valueText={`ρ ${STOPS[i]}`} /></div>
      <div className="num flex justify-between text-ui">
        {STOPS.map((r) => (
          <button key={r} type="button" onClick={() => onChange(r)} className={`min-h-8 w-12 ${r === rho && !disabled ? "font-semibold" : "text-ink-2"}`} tabIndex={-1} aria-hidden>{r.toFixed(2)}</button>
        ))}
      </div>
    </div>
  );
}

export function Swatch({ id }: { id: string }) {
  return <span className="size-3 shrink-0 rounded-patch" style={{ background: methodColor(id) }} aria-hidden />;
}

export function MethodPicker({ methods, value, onChange, disabled }: { methods?: MethodInfo[]; value: string; onChange: (id: string) => void; disabled?: boolean }) {
  if (!methods) return <div className="skeleton h-[17rem]" />;
  return (
    <div role="group" aria-label="Method">
      {methods.map((m) => {
        const isDisabled = disabled || !m.available;
        return (
        <button
          key={m.id}
          type="button"
          aria-pressed={m.id === value}
          disabled={isDisabled}
          onClick={() => onChange(m.id)}
          className={`flex min-h-11 w-full items-center gap-3 rounded-control px-3 pt-0.5 text-left text-body font-medium ${m.id === value ? "bg-fill-2" : !isDisabled ? "hover:bg-fill" : "text-ink-2"}`}
        >
          <span className="mb-0.5 flex"><Swatch id={m.id} /></span>
          {METHODS[m.id]?.short ?? m.name}
          {!m.available && <span className="ml-auto text-caption font-normal text-ink-2">Not trained yet</span>}
          {disabled && m.available && <span className="ml-auto text-caption font-normal text-ink-2">No prediction</span>}
        </button>
      );})}
    </div>
  );
}
