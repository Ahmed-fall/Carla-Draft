"use client";

import { motion } from "motion/react";
import { useState } from "react";
import { useStill } from "@/lib/use-dark";
import { useWidth } from "./figure";

export type Series = { id: string; name: string; color: string; dash?: boolean; points: [x: number, y: number][]; band?: [x: number, lo: number, hi: number][] };
type Props = {
  series: Series[];
  xTicks: number[];
  xLabel: string;
  xFormat: (v: number) => string;
  /** Left to right from the first value to the second; pass [1, .35] to read a budget as it shrinks. */
  xDomain: [number, number];
  yTicks: number[];
  yLabel: string;
  yFormat: (v: number) => string;
  log2?: boolean;
  reference?: { y: number; label: string };
  height?: number;
  /** Names at the line ends, for up to four well-separated lines. */
  endLabels?: boolean;
  markers?: boolean;
  label: string;
};

export function LineChart({ series, xTicks, xLabel, xFormat, xDomain, yTicks, yLabel, yFormat, log2, reference, height = 300, endLabels, markers = true, label }: Props) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [at, setAt] = useState<number | null>(null);
  const still = useStill();
  const t = still ? { duration: 0 } : { duration: 0.35, ease: [0.77, 0, 0.175, 1] as const };
  const m = { t: 26, r: endLabels ? 92 : 14, b: 44, l: 46 };
  const f = log2 ? Math.log2 : (v: number) => v;
  const [y0, y1] = [f(yTicks[0]), f(yTicks[yTicks.length - 1])];
  const X = (v: number) => m.l + ((v - xDomain[0]) / (xDomain[1] - xDomain[0])) * (width - m.l - m.r);
  const Y = (v: number) => height - m.b - ((Math.min(y1, Math.max(y0, f(v))) - y0) / (y1 - y0)) * (height - m.t - m.b);
  const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p[0])))].sort((a, b) => X(a) - X(b));
  const d = (pts: [number, number][]) => pts.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`).join("");
  const nearest = (px: number) => xs.reduce((a, b) => (Math.abs(X(b) - px) < Math.abs(X(a) - px) ? b : a), xs[0]);
  const rows = at === null ? [] : series.flatMap((s) => {
    const p = s.points.find((q) => q[0] === at);
    return p ? [{ s, v: p[1] }] : [];
  }).sort((a, b) => b.v - a.v);
  const step = (dir: number) => setAt(at === null ? xs[0] : xs[Math.min(xs.length - 1, Math.max(0, xs.indexOf(at) + dir))]);

  return (
    <div ref={ref} className="relative">
      <svg
        width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="block max-w-full" role="img" aria-label={`${label}. Use the arrow keys to read values, or show the table.`} tabIndex={0}
        onPointerMove={(e) => setAt(nearest(e.clientX - e.currentTarget.getBoundingClientRect().left))}
        onPointerLeave={() => setAt(null)}
        onBlur={() => setAt(null)}
        onKeyDown={(e) => {
          if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
          e.preventDefault();
          step(e.key === "ArrowRight" ? 1 : -1);
        }}
      >
        <g className="num" fill="var(--c-ink-2)" fontSize="12">
          <text x={0} y={12}>{yLabel}</text>
          {yTicks.map((v) => (
            <g key={v}>
              <path d={`M${m.l} ${Y(v)}H${width - m.r}`} stroke="var(--c-ink)" strokeOpacity=".12" />
              <text x={m.l - 8} y={Y(v) + 4} textAnchor="end">{yFormat(v)}</text>
            </g>
          ))}
          {xTicks.map((v) => <text key={v} x={X(v)} y={height - m.b + 20} textAnchor="middle">{xFormat(v)}</text>)}
          <text x={(m.l + width - m.r) / 2} y={height - 4} textAnchor="middle">{xLabel}</text>
          {reference && (
            <>
              <path d={`M${m.l} ${Y(reference.y)}H${width - m.r}`} stroke="var(--c-ink)" strokeWidth="1.5" strokeDasharray="6 4" />
              <text x={m.l + 6} y={Y(reference.y) - 7} fill="var(--c-ink)" stroke="var(--c-bg)" strokeWidth="4" paintOrder="stroke">{reference.label}</text>
            </>
          )}
        </g>
        {at !== null && <path d={`M${X(at)} ${m.t}V${height - m.b}`} stroke="var(--c-ink)" strokeOpacity=".4" />}
        {series.map((s) => s.band && (
          <motion.path key={s.id} initial={false} animate={{ d: `${d(s.band.map((b) => [b[0], b[2]]))}L${d([...s.band].reverse().map((b) => [b[0], b[1]])).slice(1)}Z` }} transition={t} fill={s.color} opacity=".18" />
        ))}
        {series.map((s) => (
          <motion.path key={s.id} data-series={s.id} initial={false} animate={{ d: d(s.points) }} transition={t} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" strokeDasharray={s.dash ? "6 4" : undefined} />
        ))}
        {series.map((s) => s.points.map((p) => (markers || p[0] === at) && (
          <motion.circle key={`${s.id}${p[0]}`} initial={false} animate={{ cx: X(p[0]), cy: Y(p[1]) }} transition={t} r={p[0] === at ? 5.5 : 4} fill={s.color} stroke="var(--c-bg)" strokeWidth="2" />
        )))}
        {endLabels && series.map((s) => {
          const p = s.points[s.points.length - 1];
          return <text key={s.id} x={X(p[0]) + 11} y={Y(p[1]) + 4} fill="var(--c-ink)" fontSize="13">{s.name}</text>;
        })}
      </svg>
      {at !== null && rows.length > 0 && (
        <div
          role="status"
          className="num pointer-events-none absolute top-6 z-10 min-w-40 rounded-control bg-surface p-3 text-ui shadow-raised"
          style={X(at) > width / 2 ? { right: width - X(at) + 12 } : { left: X(at) + 12 }}
        >
          <p className="text-caption text-ink-2">{xLabel} {xFormat(at)}</p>
          <ul className="mt-1">
            {rows.map(({ s, v }) => (
              <li key={s.id} className="flex items-center gap-2">
                <span className="h-0.5 w-3" style={{ background: s.color }} aria-hidden />
                <span className="mr-auto text-ink-2">{s.name}</span>
                <span className="font-semibold">{yFormat(v)}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

/** Four or five round ticks from zero to just above `max`. */
export function ticks(max: number, n = 4) {
  const raw = max / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => s >= raw)!;
  return Array.from({ length: Math.ceil(max / step - 1e-9) + 1 }, (_, i) => Math.round(i * step * 1e6) / 1e6);
}
