import type { Metadata } from "next";
import { Suspense } from "react";
import { Explorer } from "@/components/demo/explorer";

export const metadata: Metadata = { title: "Frames" };
export default function Page() {
  return <Suspense><Explorer /></Suspense>;
}
