"use client";

import { ArrowLeft, ChevronLeft, ChevronRight } from "lucide-react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import type { FrameDetail } from "@/lib/api";
import { COMMANDS, LABELS, words } from "@/lib/content";
import { useCollection } from "@/lib/queries";

const TABS = [
  { id: "frame", label: "View" },
  { id: "compare", label: "Compare" },
  { id: "lab", label: "Intervene" },
] as const;
export type Tab = (typeof TABS)[number]["id"];

/** Shared top of the three frame pages. Method and budget travel with you between them. */
export function FrameHead({ id, tab, frame }: { id: string; tab: Tab; frame?: FrameDetail }) {
  const params = useSearchParams();
  const frames = useCollection("frames").data;
  const i = frames?.findIndex((f) => f.id === id) ?? -1;
  const keep = new URLSearchParams();
  for (const k of ["method", "rho", "m", "op", "mode"]) if (params.has(k)) keep.set(k, params.get(k)!);
  const qs = keep.size ? `?${keep}` : "";
  const step = (d: number) => (frames && i >= 0 ? frames[(i + d + frames.length) % frames.length] : undefined);
  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-3 py-4">
      <div className="min-w-0">
        <div className="flex items-center gap-1">
          <Link href="/explore" aria-label="All frames" className="-ml-3 grid size-11 shrink-0 place-items-center rounded-control text-ink-2 hover:bg-fill hover:text-ink"><ArrowLeft className="size-5" strokeWidth={1.75} aria-hidden /></Link>
          <h1 className="truncate pt-1 text-title font-bold">{frame ? words(frame.scenario) : <span className="skeleton inline-block h-6 w-56" />}</h1>
        </div>
        <p className="num min-h-5 text-ui text-ink-2">
          {frame && <>{COMMANDS[frame.command]} at {frame.speed.toFixed(1)} m/s, {(LABELS[frame.label] ?? frame.label).toLowerCase()}. {frame.route}, frame {frame.frame}</>}
        </p>
      </div>
      <div className="ml-auto flex items-center gap-3">
        <nav aria-label="Frame views" className="flex">
          {TABS.map((t) => (
            <Link key={t.id} href={`/${t.id}/${id}${qs}`} aria-current={t.id === tab ? "page" : undefined} className={`flex min-h-11 items-center border-b-2 px-3 pt-1 text-ui font-semibold ${t.id === tab ? "border-accent" : "border-transparent text-ink-2 hover:text-ink"}`}>
              {t.label}
            </Link>
          ))}
        </nav>
        <div data-chrome className="flex">
          {([[-1, "Previous frame", ChevronLeft], [1, "Next frame", ChevronRight]] as const).map(([d, label, Icon]) => (
            <Link key={d} href={`/${tab}/${step(d)?.id ?? id}${qs}`} aria-label={label} className="grid size-11 place-items-center rounded-control text-ink-2 hover:bg-fill hover:text-ink"><Icon className="size-5" strokeWidth={1.75} aria-hidden /></Link>
          ))}
        </div>
      </div>
    </div>
  );
}
