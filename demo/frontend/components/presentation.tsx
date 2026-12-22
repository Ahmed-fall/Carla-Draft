"use client";

import { AnimatePresence, motion } from "motion/react";
import { usePathname, useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import { useCollection } from "@/lib/queries";
import type { FrameSummary } from "@/lib/api";

const IDLE = 2000;

/** The six saved views of the talk, in the order of DEMO_SCRIPT.md. */
function tour(frames: FrameSummary[]) {
  const pick = (test: (f: FrameSummary) => boolean) => encodeURIComponent((frames.find(test) ?? frames[0]).id);
  const straight = pick((f) => f.command === 3 && f.label === "slow");
  const turn = pick((f) => f.command === 1 && f.speed > 5);
  return [
    { name: "The idea", href: "/" },
    { name: "One frame, half the tokens", href: `/frame/${straight}?method=apt&rho=0.5&path=1` },
    { name: "Four methods, one budget", href: `/compare/${turn}?rho=0.35` },
    { name: "Take the camera away", href: `/lab/${straight}?op=CAM_BLANK` },
    { name: "Lie about the speed", href: `/lab/${straight}?op=ES_SWAP_SPEED` },
    { name: "What we measured", href: "/results" },
  ];
}

/** P toggles full screen with projector-size type; the arrow keys step through the tour; an idle cursor hides. */
export function Presentation() {
  const [on, setOn] = useState(false);
  const [hud, setHud] = useState(true);
  const at = useRef(-1);
  const [label, setLabel] = useState<{ n: number; of: number; name: string } | null>(null);
  const frames = useCollection("frames").data;
  const router = useRouter();
  const path = usePathname();

  const go = useCallback((dir: 1 | -1) => {
    if (!frames) return;
    const views = tour(frames);
    at.current = Math.min(views.length - 1, Math.max(0, at.current + dir));
    const v = views[at.current];
    (document.activeElement as HTMLElement | null)?.blur();
    router.push(v.href);
    setLabel({ n: at.current + 1, of: views.length, name: v.name });
    setHud(true);
  }, [frames, router]);

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.metaKey || e.ctrlKey || e.altKey || t.closest("input:not([type=range]), textarea, select")) return;
      if (e.key.toLowerCase() === "p") {
        e.preventDefault();
        if (on) {
          setOn(false);
          if (document.fullscreenElement) void document.exitFullscreen();
        } else {
          at.current = -1;
          setLabel(null);
          setHud(true);
          setOn(true);
          // Refused without a user gesture or in an iframe; the large type still applies.
          document.documentElement.requestFullscreen?.().catch(() => {});
        }
      } else if (on && e.key === "Escape") setOn(false);
      else if (on && (e.key === "ArrowRight" || e.key === "ArrowLeft") && !t.closest("[role=slider], input, svg[tabindex]")) {
        e.preventDefault();
        go(e.key === "ArrowRight" ? 1 : -1);
      }
    };
    // The browser swallows Esc in full screen, so leaving full screen also leaves the mode.
    const full = () => !document.fullscreenElement && setOn(false);
    window.addEventListener("keydown", key);
    document.addEventListener("fullscreenchange", full);
    return () => {
      window.removeEventListener("keydown", key);
      document.removeEventListener("fullscreenchange", full);
    };
  }, [on, go]);

  useEffect(() => {
    const root = document.documentElement;
    root.classList.toggle("presenting", on);
    if (!on) return;
    let timer = 0;
    const wake = () => {
      root.classList.remove("idle");
      clearTimeout(timer);
      timer = window.setTimeout(() => root.classList.add("idle"), IDLE);
    };
    wake();
    window.addEventListener("pointermove", wake);
    return () => {
      clearTimeout(timer);
      window.removeEventListener("pointermove", wake);
      root.classList.remove("idle", "presenting");
    };
  }, [on]);

  useEffect(() => {
    if (!on || !hud) return;
    const t = setTimeout(() => setHud(false), 3500);
    return () => clearTimeout(t);
  }, [on, hud, label, path]);

  return (
    <AnimatePresence>
      {on && hud && (
        <motion.div
          role="status"
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.2, ease: [0.32, 0.72, 0, 1] }}
          className="fixed bottom-6 left-1/2 z-50 flex -translate-x-1/2 items-center gap-4 rounded-control bg-ink px-5 pt-3 pb-2.5 text-ui whitespace-nowrap text-bg shadow-raised"
        >
          {label ? (
            <>
              <span className="flex gap-1" aria-hidden>{Array.from({ length: label.of }, (_, i) => <span key={i} className={`mb-0.5 size-2 rounded-[1px] ${i < label.n ? "bg-accent" : "bg-bg/30"}`} />)}</span>
              <span className="font-semibold"><span className="sr-only">{label.n} of {label.of}: </span>{label.name}</span>
            </>
          ) : (
            <span>Presenting. Use ← and → to move through the talk, P to leave.</span>
          )}
        </motion.div>
      )}
    </AnimatePresence>
  );
}
