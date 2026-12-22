"use client";

import { useState } from "react";
import { AUDIT_ALL, AUDIT_RATIOS, BASELINES, FRAME_MS, METHODS, methodColor, PRE_VIT, RECALL, STAGES } from "@/lib/content";
import selections from "@/lib/data/selections.json";
import { RHOS, useQueryState } from "@/lib/use-query-state";
import { Bars } from "../charts/bars";
import { Figure, Legend } from "../charts/figure";
import { LineChart, type Series } from "../charts/line-chart";
import { NumberRoll } from "../number-roll";
import { Slider } from "../slider";

const ORDER = ["random_split", "apt", "lofi", "tome"];
const pct = (v: number) => `${Math.round(v * 100)}%`;
const m2 = (v: number) => `${v.toFixed(2)} m`;
const SECTION = "border-t border-line py-14 md:py-16";

export function Measured() {
  return (
    <>
      <Baselines />
      <Latency />
      <Selection />
      <AuditCharts />
      <Hazards />
    </>
  );
}

function Baselines() {
  const [params, set] = useQueryState();
  const time = params.get("metric") === "time";
  const vanilla = BASELINES.find((b) => b.method === "vanilla")!;
  const rows = ORDER.map((id) => ({ id, rows: BASELINES.filter((b) => b.method === id).sort((a, b) => b.rho - a.rho) }));
  const series: Series[] = rows.map(({ id, rows: r }) => ({
    id,
    name: METHODS[id].short,
    color: methodColor(id),
    dash: id === "random_split",
    points: [[1, time ? vanilla.s_per_frame : 0], ...r.map((b) => [b.rho, time ? b.s_per_frame : b.path_drift_m])] as [number, number][],
    band: id === "random_split" ? ([[1, ...(time ? [vanilla.s_per_frame, vanilla.s_per_frame] : [0, 0])], ...r.map((b) => [b.rho, ...(time ? [b.s_per_frame, b.s_per_frame] : b.path_drift_range)])] as [number, number, number][]) : undefined,
  }));
  return (
    <section className={SECTION}>
      <Figure
        title={time ? "A third of the tokens takes about 40% off the frame" : "Halving the tokens moves the path by 5 to 12 cm"}
        sub={time
          ? "Wall-clock time per frame when image tokens are dropped after the vision encoder."
          : "Mean distance between each method’s path and vanilla’s. APT does no better than merging at random here; LoFi and ToMe do."}
        source="M4, SimLingo, 20 junction frames, bf16, 24 GB workstation. Random is the mean of 3 seeds; its band is the seed range. Twenty frames is a pilot, so small gaps may not hold."
        controls={
          <div role="group" aria-label="Metric" className="seg">
            <button type="button" aria-pressed={!time} onClick={() => set({ metric: null })}>Path drift</button>
            <button type="button" aria-pressed={time} onClick={() => set({ metric: "time" })}>Time per frame</button>
          </div>
        }
        legend={<Legend items={series.map((s) => ({ name: s.name, color: s.color, dash: s.dash }))} />}
        table={{
          head: ["Method", "Kept", "Tokens", "Path drift, m", "Seconds per frame"],
          rows: BASELINES.map((b) => {
            const [id, extra] = b.method.split("+");
            return [`${METHODS[id].short}${extra ? ", with size bias" : ""}`, pct(b.rho), b.tokens, b.path_drift_m.toFixed(3), b.s_per_frame.toFixed(2)];
          }),
        }}
      >
        <LineChart
          label={time ? "Seconds per frame against tokens kept" : "Path drift against tokens kept"}
          series={series}
          xDomain={[1, 0.35]} xTicks={[1, 0.7, 0.5, 0.35]} xLabel="Image tokens kept" xFormat={pct}
          yTicks={time ? [0, 1, 2, 3, 4, 5, 6] : [0, 0.05, 0.1, 0.15, 0.2, 0.25]} yLabel={time ? "Seconds" : "Metres"} yFormat={(v) => v.toFixed(time ? 1 : 2)}
          reference={time ? { y: vanilla.s_per_frame, label: "Vanilla" } : undefined}
          height={380}
        />
      </Figure>
    </section>
  );
}

function Latency() {
  const decode = STAGES.find((s) => s.id === "decode")!;
  return (
    <section className={`${SECTION} grid gap-14 lg:grid-cols-2 lg:gap-20`}>
      <Figure
        title={`Writing the commentary is ${pct(decode.ms / FRAME_MS)} of the time`}
        sub="Where one vanilla frame goes. A faster vision encoder alone can save 8% at most."
        source="M6, 10,000 frames, Tesla T4, FP16, GPU time."
        table={{ head: ["Stage", "ms", "Share"], rows: STAGES.map((s) => [s.name, s.ms.toFixed(1), `${((s.ms / FRAME_MS) * 100).toFixed(1)}%`]) }}
      >
        <Bars rows={STAGES.map((s) => ({ id: s.id, name: s.name, value: s.ms, color: s.id === "vit" ? "var(--c-accent)" : "var(--c-m-random_split)" }))} max={decode.ms} format={(v) => `${Math.round(v).toLocaleString("en-US")} ms`} />
      </Figure>
      <Figure
        title="Splitting early makes the encoder 5.6× faster"
        sub="At a 35% budget. The rest of the model still reads 512 tokens, so the whole frame doesn’t speed up."
        source="M2, 100 frames, Tesla T4, FP16."
        table={{ head: ["Kept", "Patches per tile", "Encoder, ms", "Whole frame, ms", "Path drift, m"], rows: PRE_VIT.map((r) => [pct(r.rho), r.tokens, r.vit.toFixed(1), r.total, r.drift.toFixed(3)]) }}
      >
        <Bars rows={PRE_VIT.map((r) => ({ id: String(r.rho), name: r.rho === 1 ? "All patches" : `${pct(r.rho)} kept`, value: r.vit, color: r.rho === 1 ? "var(--c-m-random_split)" : "var(--c-accent)" }))} max={PRE_VIT[0].vit} format={(v) => `${v.toFixed(1)} ms`} />
      </Figure>
    </section>
  );
}

const BUDGETS = Object.keys(selections.budgets).sort() as (keyof typeof selections.budgets)[];

/** The patches M2 really chose on one frame. Budget by budget, the same 512 cells open and close. */
function Selection() {
  const [i, setI] = useState(1);
  const b = selections.budgets[BUDGETS[i]];
  return (
    <section className={`${SECTION} grid gap-10 lg:grid-cols-[1fr_20rem] lg:items-center lg:gap-16`}>
      <svg viewBox="-0.05 -0.05 32.6 16.1" className="w-full" role="img" aria-label={`Patches chosen at a ${pct(Number(BUDGETS[i]))} budget: ${b.tokens[0]} per tile. Small patches are where detail was kept.`} data-testid="selection">
        {b.tiles.map((t, tile) => (
          <g key={tile} transform={`translate(${tile * 16.5} 0)`}>
            <rect width="16" height="16" fill="var(--color-fill)" />
            {[...t].map((c, n) => (
              <g key={n} transform={`translate(${n % 16} ${Math.floor(n / 16)})`}>
                <rect width="1" height="1" fill="none" stroke="var(--c-ink)" strokeOpacity=".25" strokeWidth=".04" />
                <g className="transition-opacity duration-300" style={{ opacity: c === "1" ? 1 : 0, transitionDelay: `${(n % 16) * 8}ms` }}>
                  {[0, 1, 2, 3].map((q) => <rect key={q} x={0.05 + (q % 2) * 0.47} y={0.05 + (q >> 1) * 0.47} width=".43" height=".43" rx=".05" fill="var(--c-accent)" />)}
                </g>
              </g>
            ))}
          </g>
        ))}
      </svg>
      <div>
        <h2 className="text-title font-semibold">What the patchifier kept</h2>
        <p className="mt-2 text-ui text-ink-2">One real frame, two tiles. Orange squares are 14-pixel patches at full detail; empty ones are 28-pixel patches that stand in for four.</p>
        <p className="mt-6 flex items-baseline gap-2"><NumberRoll value={b.tokens[0]} className="text-headline font-bold" /><span className="text-ink-2">patches per tile</span></p>
        <Slider label="Budget" value={i} min={0} max={BUDGETS.length - 1} step={1} stops={BUDGETS.map((_, n) => n)} onChange={setI} valueText={pct(Number(BUDGETS[i]))} />
        <p className="num flex justify-between text-ui text-ink-2"><span>35%</span><span className="font-semibold text-ink">{pct(Number(BUDGETS[i]))} of patches</span><span>100%</span></p>
        <p className="mt-4 text-caption text-ink-2">M2 selection record {selections.sample.slice(0, 8)}. The camera frame itself can’t be shown under the dataset’s licence.</p>
      </div>
    </section>
  );
}

function AuditCharts() {
  const table = { head: ["Intervention", "Path, m", "Speed plan, m"], rows: AUDIT_ALL.map((a) => [a.name, a.path.toFixed(2), a.speed.toFixed(2)]) };
  const bars = (k: "path" | "speed") => AUDIT_ALL.map((a) => ({ id: a.name, name: a.name, value: a[k], color: a.name === "Blank camera" || (k === "speed" && a.name === "Swap speed") ? "var(--c-accent)" : "var(--c-m-random_split)" }));
  const ratios = AUDIT_RATIOS.map((r) => [r.name, `${r.path[0]} [${r.path[1]}, ${r.path[2]}]`, `${r.speed[0]} [${r.speed[1]}, ${r.speed[2]}]`]);
  return (
    <section className={SECTION}>
      <div className="grid gap-14 lg:grid-cols-2 lg:gap-20">
        <Figure title="The path follows the camera" sub="Median shift of the planned path when one input changes. Nothing else comes close to losing the image." table={table}>
          <Bars rows={bars("path")} max={1.66} format={m2} />
        </Figure>
        <Figure title="The speed plan follows the speedometer" sub="The same frames, measured on the speed plan. A wrong speed in the prompt moves it further than a blank camera." table={table}>
          <Bars rows={bars("speed")} max={6.28} format={m2} />
        </Figure>
      </div>
      <div className="mt-14">
        <Figure
          title="A wrong speed counts for as much as a missing camera"
          sub="Each row is a shift divided by the blank-camera shift, except the command’s share, which divides by all three inputs."
          source="The 95% interval for speed runs from 0.86 to 1.34, so it matches the camera; it isn’t proven to beat it. M5 phase 1, vanilla SimLingo, 100 red-light frames, seed 42, bf16. Whiskers are 95% bootstrap intervals. Red lights only, so these may not carry over to junctions."
          table={{ head: ["Ratio", "Path [95% CI]", "Speed plan [95% CI]"], rows: ratios }}
        >
          <div className="grid gap-12 lg:grid-cols-2 lg:gap-20">
            {(["path", "speed"] as const).map((k) => (
              <div key={k}>
                <h3 className="mb-4 text-ui font-semibold">{k === "path" ? "On the path" : "On the speed plan"}</h3>
                <Bars
                  rows={AUDIT_RATIOS.map((r) => ({ id: r.name, name: r.name, value: r[k][0], ci: [r[k][1], r[k][2]], color: r.name === "Swap speed" ? "var(--c-accent)" : "var(--c-m-random_split)" }))}
                  max={1.4} format={(v) => v.toFixed(v < 0.01 ? 3 : 2)} reference={{ at: 1, label: "As much as the camera" }}
                />
              </div>
            ))}
          </div>
        </Figure>
      </div>
    </section>
  );
}

function Hazards() {
  const [params, set] = useQueryState();
  const rho = (RHOS as readonly number[]).includes(Number(params.get("rho"))) ? params.get("rho")! : "0.35";
  // Fixed order, so a bar keeps its row and only its length answers the budget.
  const order = RECALL["0.35"].map((r) => r[0]);
  const rows = order.map((n) => RECALL[rho].find((r) => r[0] === n)!);
  return (
    <section className={SECTION}>
      <div className="max-w-3xl">
        <Figure
          title="The policy keeps small hazards when patches run out"
          sub="Share of small hazards that still land in a fine patch. These are synthetic scenes, so this is a check of the policy, not of driving."
          source="M3, held-out synthetic scenes, mean of 3 seeds."
          controls={
            <div role="group" aria-label="Budget" className="seg">
              {RHOS.map((r) => <button key={r} type="button" aria-pressed={String(r) === rho} onClick={() => set({ rho: String(r) })}>{pct(r)}</button>)}
            </div>
          }
          table={{ head: ["Method", ...RHOS.map((r) => `${pct(r)} kept`)], rows: order.map((n) => [n, ...RHOS.map((r) => `${(RECALL[String(r)].find((x) => x[0] === n)![1] * 100).toFixed(1)}%`)]) }}
        >
          <Bars rows={rows.map(([name, value, id]) => ({ id: name, name, value, color: methodColor(id) }))} max={1} format={(v) => `${(v * 100).toFixed(1)}%`} />
        </Figure>
      </div>
    </section>
  );
}
