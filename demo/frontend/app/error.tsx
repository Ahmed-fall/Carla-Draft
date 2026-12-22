"use client";

import { ErrorNote } from "@/components/demo/states";

/** Last resort for a crash while rendering. The visitor gets a way on, the console gets the trace. */
export default function PageError({ error, reset }: { error: Error; reset: () => void }) {
  return <div className="wrap py-24"><ErrorNote error={error} retry={reset} /></div>;
}
