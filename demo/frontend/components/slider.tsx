"use client";

import { Slider as S } from "radix-ui";

type Props = { label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; valueText?: string; stops?: readonly number[] };

export function Slider({ label, value, min, max, step, onChange, valueText, stops }: Props) {
  return (
    <S.Root value={[value]} min={min} max={max} step={step} onValueChange={([v]) => onChange(v)} className="relative flex h-11 w-full touch-none items-center select-none">
      <S.Track className="relative h-1.5 grow rounded-full bg-fill-2">
        <S.Range className="absolute h-full rounded-full bg-accent" />
        {stops?.map((s) => (
          <span key={s} className="absolute top-1/2 size-1.5 -translate-1/2 rounded-full bg-ink-3" style={{ left: `${((s - min) / (max - min)) * 100}%` }} />
        ))}
      </S.Track>
      <S.Thumb
        aria-label={label}
        aria-valuetext={valueText}
        className="relative block size-6 rounded-[5px] bg-accent shadow-[0_0_0_2px_var(--c-surface),0_1px_4px_rgb(12_18_28/.35)] transition-transform duration-150 ease-out before:absolute before:-inset-2.5 active:scale-110"
      />
    </S.Root>
  );
}
