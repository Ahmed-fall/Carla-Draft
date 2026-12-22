import type { Metadata } from "next";
import { Suspense } from "react";
import { Results } from "@/components/results/results";

export const metadata: Metadata = { title: "Results", description: "Measured results from the DriveSPLIT project: drift and latency of token-pruning baselines, the shortcut audit, and patch selections." };
export default function Page() {
  return <Suspense><Results /></Suspense>;
}
