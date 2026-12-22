"use client";

import { useEffect, useRef } from "react";

/** Runs `fn` the first time the element is mostly on screen. */
export function useOnceInView<T extends Element>(fn: () => void, amount = 0.6) {
  const ref = useRef<T>(null);
  const cb = useRef(fn);
  useEffect(() => {
    cb.current = fn;
  });
  useEffect(() => {
    const io = new IntersectionObserver(
      ([e]) => {
        if (!e.isIntersecting) return;
        io.disconnect();
        cb.current();
      },
      { threshold: amount },
    );
    io.observe(ref.current!);
    return () => io.disconnect();
  }, [amount]);
  return ref;
}
