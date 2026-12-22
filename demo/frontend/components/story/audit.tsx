"use client";

import { AnimatePresence, motion } from "motion/react";
import Link from "next/link";
import { useState } from "react";
import { AUDIT } from "@/lib/content";
import { NumberRoll } from "../number-roll";
import { CarTop } from "./car-top";

const SPAN = 12; // metres of road shown; the ego car is 4.3 m long
const groups = [...new Set(AUDIT.map((a) => a.group))];

function Lane({ label, shift }: { label: string; shift: number }) {
  return (
    <div>
      <div className="flex items-baseline justify-between gap-4">
        <span className="text-ui font-semibold">{label}</span>
        <NumberRoll value={shift} digits={2} unit="m" className="text-title font-bold" />
      </div>
      <div className="relative mt-3 h-24 overflow-hidden rounded-control bg-[#626b75] dark:bg-[#2a323c]" aria-hidden>
        <div className="absolute inset-x-0 top-3 h-0.5 bg-[#f4f1e4]/70" />
        <div className="absolute inset-x-0 bottom-3 h-0.5 bg-[#f4f1e4]/70" />
        <div className="absolute inset-y-0 left-[4%] w-full">
          <motion.div className="absolute inset-y-0 w-full" initial={false} animate={{ x: `${(shift / SPAN) * 100}%` }} transition={{ type: "spring", duration: 0.7, bounce: 0.12 }}>
            <CarTop className="absolute top-1/2 h-10 -translate-y-1/2" color="var(--c-accent)" />
          </motion.div>
          <CarTop ghost className="absolute top-1/2 h-10 -translate-y-1/2" color="#f4f1e4" />
        </div>
      </div>
    </div>
  );
}

export function Audit() {
  const [i, setI] = useState(3);
  const a = AUDIT[i];
  return (
    <section className="bg-sunken py-24 md:py-32" aria-labelledby="audit">
      <div className="wrap">
        <h2 id="audit" className="max-w-[19ch] text-headline font-bold">Does it look at the road, or repeat what it&apos;s told?</h2>
        <p className="mt-4 max-w-[60ch] text-ink-2">
          Average error can’t tell you. So we change one input, leave the rest alone, and measure how far the plan moves. Try one.
        </p>
        <div className="mt-12 grid gap-10 md:grid-cols-[19rem_1fr] md:gap-16">
          <div className="grid content-start gap-6">
            {groups.map((g) => (
              <div key={g} role="group" aria-label={g}>
                <p className="mb-1 text-ui text-ink-2">{g}</p>
                {AUDIT.map((x, n) =>
                  x.group !== g ? null : (
                    <button
                      key={x.op}
                      type="button"
                      aria-pressed={n === i}
                      onClick={() => setI(n)}
                      className={`-mx-3 flex min-h-11 w-[calc(100%+1.5rem)] items-center gap-3 rounded-control px-3 pt-0.5 text-left text-body font-medium ${n === i ? "bg-surface" : "hover:bg-fill"}`}
                    >
                      <span className={`mb-0.5 size-3 rounded-patch ${n === i ? "bg-accent" : "bg-fill-2"}`} aria-hidden />
                      {x.op}
                    </button>
                  ),
                )}
              </div>
            ))}
          </div>
          <div>
            <div className="grid gap-8">
              <Lane label="The path moves" shift={a.path} />
              <Lane label="The speed plan moves" shift={a.speed} />
            </div>
            <div className="mt-8 grid min-h-[7.5rem]" aria-live="polite">
              <AnimatePresence initial={false}>
                <motion.p
                  key={i}
                  className="col-start-1 row-start-1 max-w-[46ch] text-title font-semibold"
                  initial={{ opacity: 0, filter: "blur(4px)" }}
                  animate={{ opacity: 1, filter: "blur(0px)" }}
                  exit={{ opacity: 0, filter: "blur(4px)" }}
                  transition={{ duration: 0.2 }}
                >
                  {a.says}
                </motion.p>
              </AnimatePresence>
            </div>
            <p className="mt-4 text-caption text-ink-2">
              Median of 100 red-light frames on vanilla SimLingo, drawn to scale: the dashed car is the original plan.{" "}
              <Link href="/results" className="link">All ten interventions and their intervals</Link>
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
