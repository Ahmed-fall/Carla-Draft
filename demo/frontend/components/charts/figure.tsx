"use client";

import { Table2 } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";

export type TableData = { head: string[]; rows: (string | number)[][] };

/** A chart with its title, its source line and the same numbers as a table. */
export function Figure({ title, sub, source, table, legend, controls, simulated, children }: {
  title: string; sub?: ReactNode; source?: ReactNode; table: TableData; legend?: ReactNode; controls?: ReactNode; simulated?: boolean; children: ReactNode;
}) {
  const [asTable, setAsTable] = useState(false);
  return (
    <figure className="min-w-0">
      <figcaption>
        <h2 className="text-title font-semibold">{title}{simulated && <span className="font-normal text-ink-2"> (simulated)</span>}</h2>
        {sub && <p className="mt-1 max-w-[62ch] text-ui text-ink-2">{sub}</p>}
      </figcaption>
      <div className="mt-4 mb-3 flex min-h-11 flex-wrap items-center gap-x-6 gap-y-3">
        {controls}
        {!asTable && legend}
        <button type="button" aria-pressed={asTable} onClick={() => setAsTable(!asTable)} className="btn btn-quiet ml-auto px-3 font-medium">
          <Table2 className="mb-0.5 size-4" strokeWidth={1.75} aria-hidden />{asTable ? "Show chart" : "Show table"}
        </button>
      </div>
      {asTable ? <DataTable {...table} /> : children}
      {source && <p className="mt-3 text-caption text-ink-2">{source}</p>}
    </figure>
  );
}

function DataTable({ head, rows }: TableData) {
  return (
    <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Table view">
      <table className="num w-full border-collapse text-ui">
        <thead><tr className="border-b border-line text-ink-2">{head.map((h, i) => <th key={h} scope="col" className={`py-2 pr-4 font-medium ${i ? "text-right" : "text-left"}`}>{h}</th>)}</tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-b border-line">
              {r.map((c, j) => (j ? <td key={j} className="py-2 pr-4 text-right">{c}</td> : <th key={j} scope="row" className="py-2 pr-4 text-left font-medium">{c}</th>))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Legend({ items }: { items: { name: string; color: string; dash?: boolean; note?: string }[] }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-ui text-ink-2">
      {items.map((s) => (
        <li key={s.name} className="flex items-center gap-1.5">
          <svg width="20" height="8" aria-hidden><path d="M1 4H19" stroke={s.color} strokeWidth="2.5" strokeDasharray={s.dash ? "5 3" : undefined} /></svg>
          {s.name}{s.note && ` (${s.note})`}
        </li>
      ))}
    </ul>
  );
}

/** Charts are laid out in real pixels, so their text never scales with the container. */
export function useWidth<T extends Element>(initial = 640) {
  const ref = useRef<T>(null);
  const [w, setW] = useState(initial);
  useEffect(() => {
    const o = new ResizeObserver(([e]) => setW(Math.max(200, Math.round(e.contentRect.width))));
    o.observe(ref.current!);
    return () => o.disconnect();
  }, []);
  return [ref, w] as const;
}
