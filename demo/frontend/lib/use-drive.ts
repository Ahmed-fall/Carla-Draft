"use client";

import { useEffect, useState, useSyncExternalStore } from "react";

/** Seconds covered by the speed plan. */
export const SPAN = 2.5;
const HOLD = 1100;

export type Drive = ReturnType<typeof makeDrive>;

/**
 * One clock for everything that plays a plan, so the camera, the map and the read-out can't drift apart. Listeners get
 * the time directly, outside React: the pictures redraw sixty times a second and nothing re-renders.
 */
function makeDrive() {
  let t = 0;
  let playing = false;
  let raf = 0;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const ticks = new Set<(t: number) => void>();
  const watchers = new Set<() => void>();
  const emit = (v: number) => {
    t = v;
    ticks.forEach((f) => f(v));
  };
  const set = (v: boolean) => {
    playing = v;
    watchers.forEach((f) => f());
  };
  const stop = () => {
    cancelAnimationFrame(raf);
    clearTimeout(timer);
    if (!playing) return;
    set(false);
    emit(0);
  };
  const play = (delay = 0) => {
    stop();
    set(true);
    // With reduced motion the drive is a few still pictures, half a second apart.
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const t0 = performance.now() + delay;
    const tick = (now: number) => {
      const real = Math.min(SPAN, Math.max(0, now - t0) / 1000);
      const v = still ? Math.floor(real * 2) / 2 : real;
      if (v !== t) emit(v);
      if (real < SPAN) raf = requestAnimationFrame(tick);
      else timer = setTimeout(stop, HOLD);
    };
    raf = requestAnimationFrame(tick);
  };
  return {
    play,
    stop,
    isPlaying: () => playing,
    watch: (f: () => void) => {
      watchers.add(f);
      return () => void watchers.delete(f);
    },
    /** Calls back at once with the current time, then on every frame of the drive. */
    onTick: (f: (t: number) => void) => {
      ticks.add(f);
      f(t);
      return () => void ticks.delete(f);
    },
  };
}

export function useDrive(): Drive {
  const [drive] = useState(makeDrive);
  useEffect(() => drive.stop, [drive]);
  return drive;
}
export const usePlaying = (d: Drive) => useSyncExternalStore(d.watch, d.isPlaying, () => false);
