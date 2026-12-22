"use client";

import { Pause, Play } from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { along, line, type Extent } from "@/lib/frame-view";
import type { Pt } from "@/lib/geometry";
import { useStill } from "@/lib/use-dark";

const SPAN = 2.5; // seconds covered by the speed plan
const MORPH = { duration: 0.32, ease: [0.77, 0, 0.175, 1] as const };

export type Track = { path: readonly Pt[]; speed_wps: readonly Pt[] };
type Props = {
  extent: Extent;
  plan: Track;
  color: string;
  name: string;
  base?: Track | null;
  baseName?: string;
  route?: readonly Pt[];
  targets?: readonly Pt[];
  /** Path point under the pointer, shared between columns on the compare page. */
  hover?: number | null;
  onHover?: (i: number | null) => void;
  playable?: boolean;
  className?: string;
};

/** The plan from above. The car drives up the page; right on the page is right for the car. */
export function Bev({ extent: e, plan, color, name, base, baseName = "Vanilla", route, targets, hover, onHover, playable, className = "" }: Props) {
  const w = e.y1 - e.y0;
  const h = e.x1 - e.x0;
  const u = h / 100; // one hundredth of the height, so marks keep their size whatever the window shows
  const still = useStill();
  const morph = still ? { duration: 0 } : MORPH;
  const [playing, setPlaying] = useState(false);
  const raf = useRef(0);
  const cars = [useRef<SVGGElement>(null), useRef<SVGGElement>(null)];
  const clock = useRef<HTMLSpanElement>(null);

  const [carA, carB] = cars;
  const place = (t: number) => {
    for (const [ref, track] of [[carA, plan], [carB, base]] as const) {
      if (!ref.current || !track) continue;
      const { p, heading } = along(track.speed_wps, t);
      ref.current.setAttribute("transform", `translate(${p[0]} ${p[1]}) rotate(${(heading * 180) / Math.PI})`);
    }
    if (clock.current) clock.current.textContent = `${t.toFixed(1)} s`;
  };
  useEffect(() => {
    if (!playing) return;
    const t0 = performance.now();
    const tick = (now: number) => {
      const t = Math.min(SPAN, Math.max(0, now - t0) / 1000);
      place(t);
      if (t < SPAN) raf.current = requestAnimationFrame(tick);
      else setTimeout(() => setPlaying(false), 700);
    };
    raf.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf.current);
    // Restarting on new data would jump the car mid-drive; the next play picks it up.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing]);
  useEffect(() => {
    if (!playing) place(0);
  });

  const rings = useMemo(() => {
    const step = h > 70 ? 20 : 10;
    return Array.from({ length: Math.floor(e.x1 / step) }, (_, i) => (i + 1) * step).filter((d) => d < e.x1 - 1);
  }, [h, e.x1]);

  const pick = (ev: React.PointerEvent<SVGSVGElement>) => {
    const r = ev.currentTarget.getBoundingClientRect();
    const x = e.x1 - ((ev.clientY - r.top) / r.height) * h;
    const y = e.y0 + ((ev.clientX - r.left) / r.width) * w;
    let best = 0;
    plan.path.forEach((p, i) => {
      if (Math.hypot(p[0] - x, p[1] - y) < Math.hypot(plan.path[best][0] - x, plan.path[best][1] - y)) best = i;
    });
    onHover!(best);
  };

  return (
    <div className={`relative overflow-hidden rounded-control bg-sunken ${className}`} style={{ aspectRatio: `${w} / ${h}` }}>
      <svg
        viewBox={`${e.y0} ${-e.x1} ${w} ${h}`}
        className="absolute inset-0 size-full"
        role="img"
        aria-label={`Plan from above. ${name}: path ends ${plan.path.at(-1)![0].toFixed(1)} metres ahead and ${Math.abs(plan.path.at(-1)![1]).toFixed(1)} metres to the ${plan.path.at(-1)![1] < 0 ? "left" : "right"}.`}
        onPointerMove={onHover ? pick : undefined}
        onPointerLeave={onHover ? () => onHover(null) : undefined}
      >
        <g stroke="var(--c-ink)" strokeOpacity=".13" fill="none">
          {rings.map((d) => <circle key={d} cx="0" cy="0" r={d} strokeWidth={u * 0.3} />)}
          <path d={`M0 ${-e.x1}V${-e.x0}`} strokeWidth={u * 0.3} />
        </g>
        {/* Ego frame (x forward, y right) to the page: x points up. */}
        <g transform="matrix(0 -1 1 0 0 0)" fill="none" strokeLinecap="round" strokeLinejoin="round">
          {route && <path d={line([[0, 0], ...route])} stroke="var(--c-ink)" strokeOpacity=".16" strokeWidth={3.4} strokeLinecap="butt" />}
          {targets?.map((t, i) => (
            <g key={i} transform={`translate(${t[0]} ${t[1]})`} stroke="var(--c-ink-2)" strokeWidth={u * 0.7}>
              <path d={`M${-u * 1.8} 0H${u * 1.8}M0 ${-u * 1.8}V${u * 1.8}`} />
            </g>
          ))}
          {base && <motion.path animate={{ d: line([[0, 0], ...base.path]) }} initial={false} transition={morph} stroke="var(--c-ink)" strokeWidth={u * 0.8} strokeDasharray={`${u * 2} ${u * 1.8}`} />}
          <motion.path animate={{ d: line([[0, 0], ...plan.path]) }} initial={false} transition={morph} stroke={color} strokeWidth={u * 1.3} />
          {plan.speed_wps.map((p, i) => (
            <motion.circle key={i} initial={false} animate={{ cx: p[0], cy: p[1] }} transition={morph} r={u * 1.15} fill={color} stroke="var(--c-sunken)" strokeWidth={u * 0.5} />
          ))}
          {hover != null && plan.path[hover] && (
            <circle cx={plan.path[hover][0]} cy={plan.path[hover][1]} r={u * 2.6} stroke="var(--c-ink)" strokeWidth={u * 0.8} />
          )}
          {base && <g ref={carB} opacity={playing ? 1 : 0}><rect x={-2.2} y={-0.95} width={4.4} height={1.9} rx=".5" stroke="var(--c-ink)" strokeWidth={u * 0.5} strokeDasharray={`${u} ${u}`} /></g>}
          <g ref={carA}>
            <rect x={-2.2} y={-0.95} width={4.4} height={1.9} rx=".5" fill={color} />
            <rect x={0.35} y={-0.75} width={0.8} height={1.5} rx=".2" fill="#10161d" opacity=".75" />
          </g>
        </g>
        <g fill="var(--c-ink-2)" fontSize={u * 3.6} textAnchor="end" stroke="var(--c-sunken)" strokeWidth={u * 1.2} paintOrder="stroke">
          {rings.map((d) => <text key={d} x={-u} y={-d - u}>{d} m</text>)}
        </g>
      </svg>
      {playable && (
        <button type="button" onClick={() => setPlaying(!playing)} className="btn absolute bottom-2 left-2 bg-surface px-3 text-ink shadow-[0_0_0_1px_var(--color-line)]">
          {playing ? <Pause className="mb-0.5 size-4" aria-hidden /> : <Play className="mb-0.5 size-4" aria-hidden />}
          {playing ? <span ref={clock} className="num w-9 text-left">0.0 s</span> : "Drive it"}
        </button>
      )}
      {base && <span className="sr-only">Dashed line: {baseName}.</span>}
    </div>
  );
}

export function BevLegend({ color, name, baseName, route }: { color: string; name: string; baseName?: string; route?: boolean }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-caption text-ink-2">
      <li className="flex items-center gap-1.5"><svg width="18" height="8" aria-hidden><path d="M1 4H17" stroke={color} strokeWidth="3" strokeLinecap="round" /></svg>{name} path</li>
      <li className="flex items-center gap-1.5"><svg width="8" height="8" aria-hidden><circle cx="4" cy="4" r="3.5" fill={color} /></svg>Position every 0.25 s</li>
      {baseName && <li className="flex items-center gap-1.5"><svg width="18" height="8" aria-hidden><path d="M1 4H17" stroke="var(--c-ink)" strokeWidth="2" strokeDasharray="4 3" /></svg>{baseName}</li>}
      {route && <li className="flex items-center gap-1.5"><svg width="18" height="8" aria-hidden><path d="M0 4H18" stroke="var(--c-ink)" strokeOpacity=".2" strokeWidth="8" /></svg>Route</li>}
      {route && <li className="flex items-center gap-1.5"><svg width="10" height="10" aria-hidden><path d="M0 5H10M5 0V10" stroke="var(--c-ink-2)" strokeWidth="2" /></svg>Target points</li>}
    </ul>
  );
}
