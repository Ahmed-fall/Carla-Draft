import type { Metadata } from "next";
import { Suspense } from "react";
import { Compare } from "@/components/demo/compare";
import { words } from "@/lib/content";

type Props = { params: Promise<{ id: string }> };
const read = async (p: Props["params"]) => decodeURIComponent((await p).id);

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  return { title: `Compare: ${words((await read(params)).split("--")[0])}` };
}

export default async function Page({ params }: Props) {
  return <Suspense><Compare id={await read(params)} /></Suspense>;
}
