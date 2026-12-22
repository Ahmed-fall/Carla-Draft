"use client";

import { useQueryState } from "@/lib/use-query-state";
import { DataNotice } from "../demo/states";
import { DemoDb } from "./demo-db";
import { Measured } from "./measured";

export function Results() {
  const [params, set] = useQueryState();
  const demo = params.get("data") === "demo";
  return (
    <>
      {demo && <DataNotice />}
      <div className="wrap-app pb-16">
        <div className="flex flex-wrap items-end justify-between gap-x-10 gap-y-5 pt-8 pb-10">
          <div>
            <h1 className="text-headline font-bold">Results</h1>
            <p className="mt-2 max-w-[60ch] text-ink-2">
              {demo ? "The metrics stored in the demo’s own database, as the API returns them." : "What the team has measured so far, with the sample size under every chart."}
            </p>
          </div>
          <div role="group" aria-label="Source" className="seg">
            <button type="button" aria-pressed={!demo} onClick={() => set({ data: null })}>Measured</button>
            <button type="button" aria-pressed={demo} onClick={() => set({ data: "demo" })}>Demo database</button>
          </div>
        </div>
        {demo ? <DemoDb /> : <Measured />}
      </div>
    </>
  );
}
