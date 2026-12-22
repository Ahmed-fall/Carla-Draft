"use client";

import { ArrowUp, CornerUpLeft, CornerUpRight } from "lucide-react";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import type { Camera } from "@/lib/geometry";
import { buildQuadtree, maxTokens, type Quadtree } from "@/lib/quadtree";
import { corridor, drawScene, hazardBoxes, makeProps, type World } from "@/lib/scene";
import { useDark, useStill } from "@/lib/use-dark";
import { Slider } from "./slider";
import { NumberRoll } from "./number-roll";

const TURN = { left: -0.02, straight: 0, right: 0.02 } as const;
type Turn = keyof typeof TURN;
const REST_RHO = 0.35;

/** The budget is spent in splits of 3, so the patch count is exact without running the tree. */
const spent = (cols: number, rows: number, rho: number) => {
  const roots = cols * rows;
  return roots + 3 * Math.max(0, Math.floor((Math.round(maxTokens(cols, rows) * rho) - roots) / 3));
};

export function HeroDrive() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const section = useRef<HTMLElement>(null);
  const dark = useDark();
  const still = useStill();
  const [turn, setTurn] = useState<Turn>("straight");
  const [rho, setRho] = useState(REST_RHO);
  const [grid, setGrid] = useState({ cols: 16, rows: 8 });
  // Read by the animation loop every frame, so they stay out of React's render path.
  const live = useRef({ rho: REST_RHO, turn: "straight" as Turn, dark: false, pointer: null as { x: number; y: number } | null, dirty: true });
  const props = useMemo(() => makeProps(11, true), []);

  useEffect(() => {
    Object.assign(live.current, { rho, turn, dark, dirty: true });
  }, [rho, turn, dark]);

  useEffect(() => {
    const cv = canvas.current!;
    const host = section.current!;
    const ctx = cv.getContext("2d")!;
    const layer = () => {
      const c = document.createElement("canvas");
      return { c, x: c.getContext("2d")! };
    };
    const full = layer();
    const steps = [layer(), layer(), layer(), layer()]; // 16, 4, 2 and 1 texels per 56 px region
    let w = 0, h = 0, cols = 16, rows = 8;
    let cam: Camera;
    let tree: Quadtree | undefined;
    let heat = new Float32Array(0);
    let k = 0, travelled = 40, time = 0, shownRho = still ? REST_RHO : 1;
    let last = 0, raf = 0, visible = true;

    const resize = () => {
      const r = cv.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, r.width > 1600 ? 1 : 1.5);
      w = cv.width = Math.round(r.width * dpr);
      h = cv.height = Math.round(r.height * dpr);
      // Narrow screens get one of the two tiles, so a patch stays big enough to see.
      cols = r.width < 720 ? 8 : 16;
      rows = 8;
      setGrid((g) => (g.cols === cols ? g : { cols, rows }));
      full.c.width = w;
      full.c.height = h;
      [16, 4, 2, 1].forEach((t, i) => {
        steps[i].c.width = cols * t;
        steps[i].c.height = rows * t;
      });
      cam = cols === 16 ? { w, h, f: w * 0.4, cx: w * 0.6, cy: h * 0.66, z: 2, back: 1.5 } : { w, h, f: w * 0.75, cx: w * 0.5, cy: h * 0.5, z: 2, back: 1.5 };
      heat = new Float32Array(cols * rows * 4);
      tree = undefined;
      live.current.dirty = true;
    };

    const world = (): World => {
      const gate = 96 - (travelled % 96);
      return {
        k, travelled, props, horizonShift: k * 60,
        actors: [
          { kind: "car", s: 23 + Math.sin(time * 0.35) * 5, lat: 0.1, color: "#2f5d8c" },
          { kind: "car", s: 120 - ((time * 24) % 150), lat: -3.5, color: "#d9d4c7", oncoming: true },
          { kind: "person", s: gate, lat: 6.6 - (14 * (96 - gate)) / 62, stride: time * 9 },
          { kind: "light", s: gate + 3, lat: 6.5, state: gate > 45 ? "red" : "green" },
        ],
      };
    };

    const frame = (now: number) => {
      raf = requestAnimationFrame(frame);
      const dt = Math.min(0.05, (now - last) / 1000 || 0.016);
      last = now;
      const L = live.current;
      if (!visible || !w || (still && !L.dirty)) return;
      L.dirty = false;
      if (still) {
        k = TURN[L.turn];
        shownRho = L.rho;
      } else {
        time += dt;
        travelled += dt * 9;
        k += (TURN[L.turn] - k) * (1 - Math.exp(-dt * 2.6));
        // Opens at full detail, then lets go of what it doesn't need.
        shownRho += (L.rho - shownRho) * (1 - Math.exp(-dt * (time < 2.5 ? 1.9 : 12)));
      }

      const wd = world();
      drawScene(full.x, cam, wd, L.dark);
      let from: CanvasImageSource = full.c;
      for (const s of steps) {
        s.x.imageSmoothingEnabled = true;
        s.x.drawImage(from, 0, 0, s.c.width, s.c.height);
        from = s.c;
      }

      const cw = w / cols, ch = h / rows;
      const lane = corridor(cam, k);
      const boxes = hazardBoxes(cam, wd);
      const ptr = L.pointer;
      const next = buildQuadtree(cols, rows, shownRho, (x, y, size) => {
        const x0 = x * cw, y0 = y * ch, x1 = x0 + size * cw, y1 = y0 + size * ch;
        const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
        let s = Math.max(lane(mx, my), lane(mx, y1) * 0.8) * 0.8;
        for (const b of boxes) if (b.x < x1 && b.x + b.w > x0 && b.y < y1 && b.y + b.h > y0) s = Math.max(s, b.weight + 0.3);
        // Below the horizon beats sky: with budget to spare, spend it on the ground first.
        const across = Math.exp(-(((mx - cam.cx) / (w * 0.24)) ** 2));
        s += my > cam.cy - ch * 0.7 ? across * 0.3 * Math.exp(-Math.abs(my - cam.cy) / (h * 0.16)) + 0.05 : 0.04 * (my / h);
        if (ptr) {
          const d = Math.hypot((mx - ptr.x * w) / cw, (my - ptr.y * h) / ch);
          s = Math.max(s, 1.45 * Math.exp((-d * d) / 1.6));
        }
        return s;
      }, tree);

      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(steps[3].c, 0, 0, w, h);
      const grid14 = new Path2D();
      const gridBig = new Path2D();
      const W2 = cols * 2;
      const mw = cw / 2, mh = ch / 2;
      for (let i = 0; i < cols * rows; i++) {
        const cx = i % cols, cy = (i / cols) | 0;
        const X = cx * cw, Y = cy * ch;
        if (!next.roots[i]) {
          gridBig.rect(X, Y, cw, ch);
          continue;
        }
        for (let q = 0; q < 4; q++) {
          const qx = cx * 2 + (q & 1), qy = cy * 2 + (q >> 1);
          const m = qy * W2 + qx;
          const mX = qx * mw, mY = qy * mh;
          if (next.mids[m]) {
            ctx.drawImage(full.c, mX, mY, mw, mh, mX, mY, mw, mh);
            grid14.rect(mX, mY, mw, mh);
            grid14.moveTo(mX + mw / 2, mY);
            grid14.lineTo(mX + mw / 2, mY + mh);
            grid14.moveTo(mX, mY + mh / 2);
            grid14.lineTo(mX + mw, mY + mh / 2);
            if (tree && !tree.mids[m]) heat[m] = 1;
          } else {
            ctx.drawImage(steps[1].c, qx * 2, qy * 2, 2, 2, mX, mY, mw, mh);
            gridBig.rect(mX, mY, mw, mh);
          }
        }
      }
      ctx.lineWidth = 1;
      ctx.strokeStyle = L.dark ? "rgb(255 255 255 / .07)" : "rgb(20 30 45 / .09)";
      ctx.stroke(gridBig);
      ctx.strokeStyle = L.dark ? "rgb(255 255 255 / .16)" : "rgb(255 255 255 / .3)";
      ctx.stroke(grid14);
      // A patch that has just been split glows, then settles.
      ctx.strokeStyle = "#f47230";
      ctx.lineWidth = Math.max(1.5, w / 900);
      for (let m = 0; m < heat.length; m++) {
        if (heat[m] < 0.03) continue;
        ctx.globalAlpha = heat[m];
        ctx.strokeRect((m % W2) * mw + 1, ((m / W2) | 0) * mh + 1, mw - 2, mh - 2);
        heat[m] *= still ? 0 : Math.exp(-dt * 4.5);
      }
      ctx.globalAlpha = 1;
      tree = next;
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(cv);
    const io = new IntersectionObserver(([e]) => (visible = e.isIntersecting));
    io.observe(cv);
    const move = (e: PointerEvent) => {
      const r = cv.getBoundingClientRect();
      const x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
      const over = e.target instanceof Element && e.target.closest("[data-hud]");
      live.current.pointer = over || y > 1 || y < 0 ? null : { x, y };
      live.current.dirty = true;
    };
    const leave = () => {
      live.current.pointer = null;
      live.current.dirty = true;
    };
    host.addEventListener("pointermove", move);
    host.addEventListener("pointerdown", move);
    host.addEventListener("pointerleave", leave);
    raf = requestAnimationFrame(frame);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      io.disconnect();
      host.removeEventListener("pointermove", move);
      host.removeEventListener("pointerdown", move);
      host.removeEventListener("pointerleave", leave);
    };
  }, [props, still]);

  const total = maxTokens(grid.cols, grid.rows);
  return (
    <section ref={section} className="relative isolate flex flex-col md:h-[min(100svh,64rem)] md:min-h-[44rem]">
      <div className="wrap pt-24 md:pt-[min(15vh,9rem)]">
        <h1 className="text-display font-extrabold">Look hard <br className="hidden sm:block" />where it matters.</h1>
        <p className="mt-5 max-w-[41ch] text-body text-ink md:max-w-[38ch]">
          A driving model pays as much for empty sky as for a pedestrian. DriveSPLIT spends its patches on the road ahead, then checks that the
          model still looks and still listens.
        </p>
        <div className="mt-6 flex flex-wrap gap-3">
          <Link href="/explore" className="btn btn-primary">Open the demo</Link>
          <a href="#how" className="btn btn-quiet">See how it works</a>
        </div>
      </div>

      <canvas
        ref={canvas}
        role="img"
        aria-label="A drawn driving scene cut into patches. The road ahead, cars and pedestrians keep small sharp patches; sky and buildings fall into large flat blocks."
        className="mt-8 aspect-square w-full md:absolute md:inset-0 md:-z-10 md:mt-0 md:aspect-auto md:h-full"
      />

      <div className="wrap relative -mt-6 md:mt-auto md:pb-8">
        <div data-hud className="w-full rounded-panel bg-surface p-4 shadow-raised md:max-w-[25rem] md:p-5">
          <div className="flex items-baseline justify-between gap-4">
            <span className="text-ui font-semibold">Token budget</span>
            <span className="text-ui text-ink-2">
              <NumberRoll value={spent(grid.cols, grid.rows, rho)} className="font-semibold text-ink" /> of {total.toLocaleString("en-US")} patches
            </span>
          </div>
          <Slider label="Token budget" value={rho} min={0.1} max={1} step={0.05} onChange={setRho} valueText={`${Math.round(rho * 100)}% of the patches`} />
          <div className="mt-1 flex items-center justify-between gap-3">
            <span className="text-ui font-semibold" id="cmd">Command</span>
            <div role="group" aria-labelledby="cmd" className="seg">
              {([["left", "Left", CornerUpLeft], ["straight", "Straight", ArrowUp], ["right", "Right", CornerUpRight]] as const).map(([id, label, Icon]) => (
                <button key={id} type="button" aria-pressed={turn === id} onClick={() => setTurn(id)} className="inline-flex items-center gap-1.5 !px-2.5">
                  <Icon className="mb-0.5 hidden size-4 sm:block" strokeWidth={2} aria-hidden />
                  {label}
                </button>
              ))}
            </div>
          </div>
          <p className="mt-3 text-caption text-ink-2">Drawn live in your browser to show the idea. It isn&apos;t the trained policy.</p>
        </div>
      </div>
    </section>
  );
}
