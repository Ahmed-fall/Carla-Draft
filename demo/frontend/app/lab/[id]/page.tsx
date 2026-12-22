import type { Metadata } from "next";
import { Suspense } from "react";
import { Lab } from "@/components/demo/lab";
import { words } from "@/lib/content";

type Props = { params: Promise<{ id: string }> };
const read = async (p: Props["params"]) => decodeURIComponent((await p).id);

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  return { title: `Intervene: ${words((await read(params)).split("--")[0])}` };
}

export default async function Page({ params }: Props) {
  return <Suspense><Lab id={await read(params)} /></Suspense>;
}
