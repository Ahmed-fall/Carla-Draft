"use client";

import { useSyncExternalStore } from "react";

function subscribe(cb: () => void) {
  const o = new MutationObserver(cb);
  o.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  return () => o.disconnect();
}
/** The theme actually on screen, for canvases that can't read CSS variables. */
export const useDark = () => useSyncExternalStore(subscribe, () => document.documentElement.classList.contains("dark"), () => false);

const QUERY = "(prefers-reduced-motion: reduce)";
function subscribeMotion(cb: () => void) {
  const m = window.matchMedia(QUERY);
  m.addEventListener("change", cb);
  return () => m.removeEventListener("change", cb);
}
export const useStill = () => useSyncExternalStore(subscribeMotion, () => window.matchMedia(QUERY).matches, () => false);
