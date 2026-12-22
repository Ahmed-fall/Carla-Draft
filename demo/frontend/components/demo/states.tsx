"use client";

import { CloudOff, FlaskConical, RotateCw } from "lucide-react";
import type { ReactNode } from "react";
import { ApiError } from "@/lib/api";
import { useSimulated, useSource } from "@/lib/queries";

/** Says where the numbers come from. On every demo page, because simulated numbers must never pass for results. */
export function DataNotice() {
  const src = useSource();
  const simulated = useSimulated();
  // Shown until we know better: a late warning would be a missed one, and would push the page down.
  if (src === "api" && !simulated) return null;
  const Icon = src === "offline" ? CloudOff : FlaskConical;
  return (
    <div role="status" className="border-b border-line bg-sunken">
      <p className="wrap-app flex items-start gap-2 py-2 text-ui">
        <Icon className="mt-0.5 size-4 shrink-0" strokeWidth={1.75} aria-hidden />
        <span>
          <strong className="font-semibold">{src === "offline" ? "The demo API isn&apos;t answering. Showing the bundled copy." : "Simulated data."}</strong>{" "}
          <span className="text-ink-2">These frames and numbers are generated to exercise the demo. They aren&apos;t model results; measured ones are on the Results page.</span>
        </span>
      </p>
    </div>
  );
}

export function ErrorNote({ error, retry, children }: { error: unknown; retry?: () => void; children?: ReactNode }) {
  const known = error instanceof ApiError;
  const missing = known && error.status === 404;
  return (
    <div role="status" className="panel max-w-[42rem] p-6">
      <h2 className="text-title font-semibold">{missing ? "Not available for this replay frame" : "This didn't load"}</h2>
      <p className="mt-2 text-ink-2">
        {missing
          ? "This real frame is available, but no precomputed prediction/intervention record exists for this selection. The real camera image, tiles, and M2 overlays are still available below."
          : known ? error.message : "Something went wrong while reading the data."}
      </p>
      <div className="mt-5 flex flex-wrap gap-3">
        {!missing && retry && <button type="button" className="btn btn-primary" onClick={retry}><RotateCw className="mb-0.5 size-4" aria-hidden />Try again</button>}
        {children}
      </div>
    </div>
  );
}

export function Fact({ label, children, note }: { label: string; children: ReactNode; note?: string }) {
  return (
    <div>
      <dt className="text-caption text-ink-2">{label}</dt>
      <dd className="mt-0.5 text-title font-semibold">{children}</dd>
      {note && <dd className="text-caption text-ink-2">{note}</dd>}
    </div>
  );
}
