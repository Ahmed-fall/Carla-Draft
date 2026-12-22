"use client";

import { useEffect, useId, useMemo, useRef, useState } from "react";
import { NARROW, NOTE, ORDER, PARTS, WIDE, type Layout, type PartId } from "@/lib/architecture";
import { PRE_VIT, TEAM } from "@/lib/content";
import selections from "@/lib/data/selections.json";
import { NumberRoll } from "../number-roll";

const KEYS: Record<string, keyof typeof selections.budgets> = { "1": "1.00", "0.7": "0.70", "0.5": "0.50", "0.35": "0.35" };
const pct = (rho: number) => `${Math.round(rho * 100)}%`;
type Row = (typeof PRE_VIT)[number];

/** The system as it stands: every box is a built part, every number in it is measured. */
export function Architecture() {
  const root = useRef<HTMLDivElement>(null);
  const [rho, setRho] = useState(0.5);
  const [pinned, setPinned] = useState<PartId>("splitter");
  const [over, setOver] = useState<PartId | null>(null);
  const [live, setLive] = useState(false);
  const row = PRE_VIT.find((r) => r.rho === rho)!;
  const shown = PARTS[over ?? pinned];

  // The moving patches only run while someone can see them.
  useEffect(() => {
    const io = new IntersectionObserver(([e]) => setLive(e.isIntersecting));
    io.observe(root.current!);
    return () => io.disconnect();
  }, []);

  const drawing = { row, over, pinned, live, onOver: setOver, onPin: setPinned };
  return (
    <section ref={root} className="wrap py-24 md:py-32" aria-labelledby="architecture">
      <div className="mb-10 flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h2 id="architecture" className="max-w-[18ch] text-headline font-bold">How the whole system fits together</h2>
          <p className="mt-4 max-w-[70ch] text-ink-2">From one camera frame to a driving plan. Select a part to see what it does.</p>
        </div>
        <div className="shrink-0">
          <p className="mb-2 text-ui font-semibold" id="kept">Patches kept</p>
          <div role="group" aria-labelledby="kept" className="seg num">
            {PRE_VIT.map((r) => <button key={r.rho} type="button" aria-pressed={r.rho === rho} onClick={() => setRho(r.rho)}>{pct(r.rho)}</button>)}
          </div>
        </div>
      </div>

      <Drawing layout={WIDE} className="max-lg:hidden" {...drawing} />
      <Drawing layout={NARROW} className="mx-auto max-w-[34rem] lg:hidden" {...drawing} />

      <div className="mt-8 grid gap-x-12 gap-y-6 border-t border-line pt-6 lg:grid-cols-[1fr_auto]">
        <div className="min-h-[9.5rem] sm:min-h-[7rem]" aria-live="polite" data-testid="part">
          <h3 className="flex flex-wrap items-baseline gap-x-3 text-title font-semibold">
            {shown.name}
            <span className="text-ui font-normal text-ink-2">{shown.owner ? names(shown.owner) : "Part of SimLingo"}</span>
          </h3>
          <p className="mt-2 max-w-[68ch] text-ink-2">{shown.text}</p>
        </div>
        <dl className="flex gap-10">
          <div>
            <dt className="text-ui text-ink-2">Patches per tile</dt>
            <dd className="mt-1 text-title font-semibold" data-testid="patches"><NumberRoll value={row.tokens} /></dd>
          </div>
          <div>
            <dt className="text-ui text-ink-2">Encoder time</dt>
            <dd className="mt-1 text-title font-semibold"><NumberRoll value={row.vit} digits={1} unit="ms" /></dd>
          </div>
        </dl>
      </div>
      <p className="mt-6 text-caption text-ink-2">M2, 100 frames, Tesla T4, FP16. These cuts come before the encoder, and the language model still reads 512 tokens.</p>
    </section>
  );
}

const names = (owner: string) => owner.split(", ").map((id) => TEAM.find((t) => t.id === id)!.name).join(" and ");

type DrawingProps = {
  layout: Layout;
  className: string;
  row: Row;
  over: PartId | null;
  pinned: PartId;
  live: boolean;
  onOver: (id: PartId | null) => void;
  onPin: (id: PartId) => void;
};

function Drawing({ layout: l, className, row, over, pinned, live, onOver, onPin }: DrawingProps) {
  const id = useId();
  const lit = over && new Set([over, ...PARTS[over].with]);
  const lines = (p: PartId) => (p === "splitter" ? [`${row.tokens.toLocaleString("en")} patches a tile`] : p === "encoder" ? [`${row.vit.toFixed(1)} ms`] : PARTS[p].lines);
  return (
    <svg viewBox={`0 0 ${l.w} ${l.h}`} className={`arch w-full ${className}`} data-live={live} role="group" aria-label="System architecture: camera and route go through DriveSPLIT and SimLingo to a driving plan, with five tools built around them.">
      <defs>
        <marker id={`${id}a`} viewBox="0 0 8 8" refX="7.5" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto">
          <path d="M0 0L8 4L0 8Z" fill="var(--c-ink-2)" />
        </marker>
      </defs>
      {l.groups.map((g) => {
        const [x, y, w, h] = g.box;
        return (
          <g key={g.label}>
            <rect x={x} y={y} width={w} height={h} rx="10" fill={g.ours ? "var(--c-accent)" : "var(--c-ink)"} fillOpacity={g.ours ? 0.1 : 0.05} stroke={g.ours ? "var(--c-accent)" : "var(--c-ink)"} strokeOpacity={g.ours ? 0.7 : 0.14} />
            <text x={x + l.inset} y={y + 29} fontSize={l.line} fontWeight="600" fill={g.ours ? "var(--c-accent-text)" : "var(--c-ink-2)"}>{g.label}</text>
          </g>
        );
      })}
      <text x={l.note[0]} y={l.note[1]} fontSize={l.line} fontWeight="600" fill="var(--c-ink-2)">{NOTE}</text>

      <g fill="none">
        {l.wires.map((w) => {
          const period = 9 * (w.load === "split" ? 1 / row.rho : 1);
          return (
            <g key={w.from + w.to} className="arch-fade" opacity={!lit || (lit.has(w.from) && lit.has(w.to)) ? 1 : 0.25}>
              <path d={w.d} stroke="var(--c-ink-2)" strokeOpacity={w.load ? 0.35 : 1} strokeWidth="1.5" markerEnd={`url(#${id}a)`} />
              {w.load && (
                <path
                  d={w.d} className="arch-flow" stroke="var(--c-accent)" strokeWidth="5" strokeDasharray={`5 ${period - 5}`}
                  style={{ "--period": `${period}px`, animationDuration: `${period / 32}s` } as React.CSSProperties}
                />
              )}
            </g>
          );
        })}
      </g>

      {ORDER.map((p) => {
        const { box: [x, y, w, h], text: [tx, ty], pic } = l.spots[p];
        const part = PARTS[p];
        const on = (over ?? pinned) === p;
        return (
          <g
            key={p} role="button" tabIndex={0} aria-pressed={pinned === p} aria-label={[part.name, part.owner, ...lines(p)].filter(Boolean).join(", ")}
            className="arch-part arch-fade" opacity={!lit || lit.has(p) ? 1 : 0.35}
            onPointerEnter={(e) => e.pointerType === "mouse" && onOver(p)}
            onPointerLeave={() => onOver(null)}
            onClick={() => onPin(p)}
            onKeyDown={(e) => {
              if (e.key !== "Enter" && e.key !== " ") return;
              e.preventDefault();
              onPin(p);
            }}
          >
            <rect x={x} y={y} width={w} height={h} rx="6" fill="var(--c-surface)" stroke={on ? "var(--c-accent)" : "var(--c-ink)"} strokeOpacity={on ? 1 : 0.2} strokeWidth={on ? 2 : 1} />
            {pic && (
              <svg x={pic[0]} y={pic[1]} width={pic[2]} height={pic[3]} viewBox={VIEW[p]} preserveAspectRatio={p === "camera" ? "xMidYMid slice" : "xMidYMid meet"} aria-hidden>
                {p === "camera" && <CameraPic />}
                {p === "splitter" && <SplitPic rho={row.rho} />}
                {p === "encoder" && <EncoderPic share={row.tokens / 1024} />}
                {p === "llm" && <TokenPic />}
                {p === "plan" && <PlanPic />}
              </svg>
            )}
            <text x={tx} y={ty} fontSize={l.name} fontWeight="600" fill="var(--c-ink)">{part.name}</text>
            {part.owner && <text x={x + w - (tx - x)} y={ty} fontSize={l.line} textAnchor="end" fill="var(--c-ink-2)">{part.owner}</text>}
            {lines(p).map((t, i) => <text key={i} x={tx} y={ty + (i + 1) * (l.line * 1.4)} fontSize={l.line} fill="var(--c-ink-2)">{t}</text>)}
          </g>
        );
      })}
    </svg>
  );
}

const VIEW: Partial<Record<PartId, string>> = { camera: "0 0 160 80", splitter: "-.1 -.1 32.7 16.2", encoder: "0 0 122 96", llm: "0 0 128 34", plan: "0 0 160 84" };

/** One street with the two tiles and the cropped bonnet marked. */
function CameraPic() {
  return (
    <>
      <rect width="160" height="80" fill="var(--c-ink)" opacity=".08" />
      <path d="M0 40V30H18V24H34V40ZM118 40V22H140V31H160V40Z" fill="var(--c-ink)" opacity=".22" />
      <path d="M0 40H160V80H0Z" fill="var(--c-ink)" opacity=".1" />
      <path d="M78 40H82L160 74V80H0V74Z" fill="var(--c-ink)" opacity=".5" />
      <path d="M80 43V46M80 49V54" stroke="var(--c-surface)" strokeWidth="1.6" />
      <path d="M84 39H92V45H84Z" fill="var(--c-ink)" opacity=".8" />
      <circle cx="106" cy="37" r="1.8" fill="var(--c-accent)" />
      <path d="M106 39V47" stroke="var(--c-accent)" strokeWidth="3" />
      <rect y="56" width="160" height="24" fill="#0b1016" opacity=".78" />
      <path d="M0 56H160" stroke="#fff" strokeDasharray="4 3" />
      <path d="M80 0V56" stroke="var(--c-surface)" strokeWidth="1.5" />
    </>
  );
}

/** M2's selection on one real frame: a filled cell is four 14 px patches, an open one is a single 28 px patch. */
function SplitPic({ rho }: { rho: number }) {
  const tiles = selections.budgets[KEYS[String(rho)]].tiles;
  const cells = useMemo(
    () => tiles.map((t) => [...t].map((c, n) => (c === "1" ? `M${(n % 16) + 0.06} ${Math.floor(n / 16) + 0.06}h.41v.41h-.41zm.47 0h.41v.41h-.41zm-.47 .47h.41v.41h-.41zm.47 0h.41v.41h-.41z` : "")).join("")),
    [tiles],
  );
  const grid = Array.from({ length: 17 }, (_, i) => `M${i} 0V16M0 ${i}H16`).join("");
  return cells.map((d, i) => (
    <g key={i} transform={`translate(${i * 16.5} 0)`}>
      <path d={grid} stroke="var(--c-ink)" strokeOpacity=".28" strokeWidth=".06" />
      <path d={d} fill="var(--c-accent)" />
    </g>
  ));
}

/** Two tiles through a stack of layers. The bars are as long as the share of patches that goes in. */
function EncoderPic({ share }: { share: number }) {
  return [0, 64].map((x) => (
    <g key={x}>
      {Array.from({ length: 12 }, (_, i) => (
        <g key={i} transform={`translate(${x} ${i * 8})`}>
          <rect width="58" height="5" rx="1" fill="var(--c-ink)" opacity=".12" />
          <rect width="58" height="5" rx="1" fill="var(--c-ink-2)" className="arch-bar" style={{ transform: `scaleX(${share})`, transitionDelay: `${i * 15}ms` }} />
        </g>
      ))}
    </g>
  ));
}

/** 512 image tokens, eight to a square. */
function TokenPic() {
  return Array.from({ length: 64 }, (_, i) => <rect key={i} x={(i % 16) * 8 + 0.75} y={Math.floor(i / 16) * 8.5 + 0.75} width="6.5" height="7" rx="1" fill="var(--c-ink-2)" opacity=".75" />);
}

function PlanPic() {
  const p = (t: number) => [80 + 46 * t * t, 80 - 72 * t];
  return (
    <>
      <path d="M62 84C62 50 78 24 104 4M98 84C98 58 116 36 146 16" stroke="var(--c-ink)" strokeOpacity=".25" fill="none" strokeWidth="1.5" />
      <path d={`M${Array.from({ length: 20 }, (_, i) => p(i / 19).join(" ")).join("L")}`} stroke="var(--c-ink)" strokeWidth="2.5" fill="none" strokeLinecap="round" />
      {Array.from({ length: 10 }, (_, i) => {
        const [x, y] = p(((i + 1) / 10) * 0.86);
        return <circle key={i} cx={x} cy={y} r="3.4" fill="var(--c-surface)" stroke="var(--c-ink)" strokeWidth="1.8" />;
      })}
    </>
  );
}
