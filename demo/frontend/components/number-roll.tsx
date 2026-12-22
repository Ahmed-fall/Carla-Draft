"use client";

import { AnimatePresence, motion } from "motion/react";
import { useState } from "react";

/** Rolls only the digits that changed, all in the direction the value moved. Screen readers get the whole number. */
export function NumberRoll({ value, digits = 0, unit, className }: { value: number; digits?: number; unit?: string; className?: string }) {
  const [last, setLast] = useState({ value, dir: 1 });
  if (last.value !== value) setLast({ value, dir: value > last.value ? 1 : -1 });
  const text = value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const chars = [...text];
  return (
    <span className={`num inline-flex ${className ?? ""}`}>
      <span className="sr-only">{text}{unit ? ` ${unit}` : ""}</span>
      <span aria-hidden className="inline-flex">
        {chars.map((c, i) => (
          <span key={chars.length - i} className="relative inline-block">
            <AnimatePresence mode="popLayout" initial={false} custom={last.dir}>
              <motion.span
                key={c}
                className="inline-block"
                custom={last.dir}
                variants={{
                  enter: (d: number) => ({ y: `${d * 45}%`, opacity: 0, filter: "blur(0.1em)" }),
                  rest: { y: 0, opacity: 1, filter: "blur(0em)" },
                  leave: (d: number) => ({ y: `${d * -45}%`, opacity: 0, filter: "blur(0.1em)" }),
                }}
                initial="enter"
                animate="rest"
                exit="leave"
                transition={{ duration: 0.22, ease: [0.32, 0.72, 0, 1] }}
              >
                {c}
              </motion.span>
            </AnimatePresence>
          </span>
        ))}
        {unit && <span className="whitespace-pre">{` ${unit}`}</span>}
      </span>
    </span>
  );
}
