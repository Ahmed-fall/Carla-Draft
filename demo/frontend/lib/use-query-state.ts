"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useCallback } from "react";

/** View state lives in the URL, so every view can be bookmarked for the talk. `null` removes a key. */
export function useQueryState() {
  const params = useSearchParams();
  const path = usePathname();
  const router = useRouter();
  const set = useCallback(
    (patch: Record<string, string | null>) => {
      const next = new URLSearchParams(window.location.search);
      for (const [k, v] of Object.entries(patch)) {
        if (v === null || v === "") next.delete(k);
        else next.set(k, v);
      }
      const qs = next.toString();
      router.replace(qs ? `${path}?${qs}` : path, { scroll: false });
    },
    [path, router],
  );
  return [params, set] as const;
}

export const RHOS = [0.7, 0.5, 0.35] as const;
export function parseRho(v: string | null, fallback = 0.5) {
  const n = Number(v);
  return (RHOS as readonly number[]).includes(n) ? n : fallback;
}
