"use client";

import { useScroll } from "motion/react";
import { useEffect, useRef, useState } from "react";
import { IMAGE, roadPoint, SIMLINGO_CAMERA, type Pt } from "@/lib/geometry";
import { buildQuadtree } from "@/lib/quadtree";
import { corridor, drawBonnet, drawScene, hazardBoxes, worldForFrame } from "@/lib/scene";
import { useDark, useStill } from "@/lib/use-dark";

const STEPS = [
  { name: "Crop the bonnet", text: "One front camera, 1024 × 512. The bottom 153 rows only show the car’s own bonnet, so they go." },
  { name: "Cut two tiles", text: "The rest becomes two 448-pixel tiles. Normally each one turns into 1,024 patches, whatever is in it." },
  { name: "Split by relevance", text: "DriveSPLIT starts coarse and splits only where the budget is best spent: the commanded lane, then anything on it." },
  { name: "Read and plan", text: "The kept patches go through the vision encoder to SimLingo. It writes one sentence, then returns 20 path points and 10 speed waypoints." },
];
const W = 1000;
const H = 600;
const clamp = (t: number) => Math.min(1, Math.max(0, t));
const ease = (t: number) => { const c = clamp(t); return c * c * (3 - 2 * c); };
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

export function HowItWorks() {
  const root = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const { scrollYProgress } = useScroll({ target: root, offset: ["start start", "end end"] });
  const [step, setStep] = useState(0);
  const dark = useDark();
  const still = useStill();

  useEffect(() => {
    const cv = canvas.current!;
    const ctx = cv.getContext("2d")!;
    const make = (w: number, h: number) => Object.assign(document.createElement("canvas"), { width: w, height: h });
    const cam = SIMLINGO_CAMERA;
    const k = 0.018;
    const world = worldForFrame({ id: "how-it-works-3", label: "slow", scenario: "PedestrianCrossing, ParkedObstacle", k });
    const scene = make(IMAGE.w, IMAGE.h);
    drawScene(scene.getContext("2d")!, cam, world, dark);
    drawBonnet(scene.getContext("2d")!, IMAGE.w, IMAGE.h, dark);
    // What the model sees: the kept rows, squeezed to 2:1.
    const model = make(896, 448);
    model.getContext("2d")!.drawImage(scene, 0, 0, IMAGE.w, IMAGE.kept, 0, 0, 896, 448);
    const small = [model, make(256, 128), make(64, 32), make(32, 16), make(16, 8)];
    small.slice(1).forEach((c, i) => c.getContext("2d")!.drawImage(small[i], 0, 0, c.width, c.height));

    const lane = corridor(cam, k);
    const boxes = hazardBoxes(cam, world);
    const sx = IMAGE.w / 16, sy = IMAGE.kept / 8;
    const score = (x: number, y: number, size: number) => {
      const x0 = x * sx, y0 = y * sy, x1 = x0 + size * sx, y1 = y0 + size * sy;
      let s = Math.max(lane((x0 + x1) / 2, (y0 + y1) / 2), lane((x0 + x1) / 2, y1)) * 0.8;
      for (const b of boxes) if (b.x < x1 && b.x + b.w > x0 && b.y < y1 && b.y + b.h > y0) s = Math.max(s, b.weight + 0.3);
      return s + 0.1 * Math.exp(-Math.abs((y0 + y1) / 2 - cam.cy) / 60);
    };
    const ink = dark ? "#e9edf2" : "#1b2430";
    const soft = dark ? "rgb(233 237 242 / .3)" : "rgb(27 36 48 / .22)";

    type Cell = { x: number; y: number; s: number };
    const cellsAt = (rho: number) => {
      const q = buildQuadtree(16, 8, rho, score);
      const out: Cell[] = [];
      for (let i = 0; i < 128; i++) {
        const cx = (i % 16) * 4, cy = Math.floor(i / 16) * 4;
        if (!q.roots[i]) { out.push({ x: cx, y: cy, s: 4 }); continue; }
        for (let a = 0; a < 4; a++) {
          const mx = cx + (a & 1) * 2, my = cy + (a >> 1) * 2;
          if (!q.mids[(my / 2) * 32 + mx / 2]) { out.push({ x: mx, y: my, s: 2 }); continue; }
          for (let b = 0; b < 4; b++) out.push({ x: mx + (b & 1), y: my + (b >> 1), s: 1 });
        }
      }
      return out;
    };
    const kept = cellsAt(0.35);
    const path = Array.from({ length: 20 }, (_, i): Pt => roadPoint(k, i + 1));
    const wps = Array.from({ length: 10 }, (_, i): Pt => roadPoint(k, (i + 1) * 1.45 - i * i * 0.05));

    const draw = (p: number) => {
      ctx.setTransform(cv.width / W, 0, 0, cv.height / H, 0, 0);
      ctx.clearRect(0, 0, W, H);
      ctx.font = "600 17px 'Overpass Variable', sans-serif";
      ctx.textBaseline = "top";
      const crop = ease(p * 1.6), tile = ease((p - 1) * 1.6), split = ease((p - 2) * 1.35), read = clamp((p - 3) * 1.25);
      const M = 30, FW = W - 2 * M;
      const say = (t: string, x: number, y: number, a = 1) => { ctx.globalAlpha = a; ctx.fillStyle = ink; ctx.fillText(t, x, y); ctx.globalAlpha = 1; };

      if (p < 1) {
        const full = FW / 2;
        const top = 40;
        const keptH = full * (IMAGE.kept / IMAGE.h);
        ctx.drawImage(scene, 0, 0, IMAGE.w, IMAGE.kept, M, top, FW, mix(keptH, FW / 2, ease((p - 0.45) * 2.2)));
        const gone = ease(p * 2.4);
        ctx.globalAlpha = 1 - gone;
        ctx.drawImage(scene, 0, IMAGE.kept, IMAGE.w, IMAGE.h - IMAGE.kept, M, top + keptH + gone * 50, FW, full - keptH);
        ctx.globalAlpha = 1;
        ctx.strokeStyle = "#f47230";
        ctx.lineWidth = 3;
        ctx.setLineDash([10, 6]);
        ctx.globalAlpha = 1 - ease((p - 0.45) * 4);
        ctx.beginPath(); ctx.moveTo(M, top + keptH); ctx.lineTo(W - M, top + keptH); ctx.stroke();
        ctx.setLineDash([]);
        ctx.globalAlpha = 1;
        say(crop < 0.6 ? "1024 × 512" : "896 × 448", M, 12);
        return;
      }

      const gap = tile * 22;
      const tw = (FW - 22 * tile) / 2;
      const u = tw / 32;
      const top = 40;
      const cells = p <= 2 ? cellsAt(1) : split < 1 ? cellsAt(mix(1, 0.35, split)) : kept;
      const spot = (c: Cell): [number, number, number] => [M + c.x * u + (c.x >= 32 ? gap : 0), top + c.y * u, c.s * u];
      const blit = (c: Cell, x: number, y: number, s: number) => {
        // Every patch carries the same amount of detail, so a big one is a blurry one.
        const src = c.s === 1 ? model : c.s === 2 ? small[2] : small[4];
        const f = src.width / 64;
        ctx.drawImage(src, c.x * f, c.y * f, c.s * f, c.s * f, x, y, s + 0.4, s + 0.4);
      };

      if (p <= 3 || read === 0) {
        ctx.imageSmoothingEnabled = p <= 2;
        if (p <= 2) {
          ctx.drawImage(model, 0, 0, 448, 448, M, top, tw, tw);
          ctx.drawImage(model, 448, 0, 448, 448, M + tw + gap, top, tw, tw);
        } else for (const c of cells) blit(c, ...spot(c));
        ctx.imageSmoothingEnabled = true;
        ctx.strokeStyle = "rgb(255 255 255 / .34)";
        ctx.lineWidth = 0.8;
        ctx.globalAlpha = tile;
        ctx.beginPath();
        for (const c of cells) ctx.rect(...spot(c), spot(c)[2]);
        ctx.stroke();
        ctx.globalAlpha = 1;
        say(p <= 2 ? "2 × 1,024 patches" : `${cells.length.toLocaleString("en-US")} of 2,048 patches`, M, 12, tile);
        return;
      }

      // Patches leave the image and line up as a sequence; the plan is read out of it.
      const cols = 40, cs = 10.4;
      const order = kept.length;
      ctx.imageSmoothingEnabled = false;
      kept.forEach((c, i) => {
        const t = ease((read * 1.7 - (i / order) * 0.9) / 0.8);
        const [x, y, s] = spot(c);
        const tx = M + (i % cols) * cs, ty = top + 26 + Math.floor(i / cols) * cs * 1.6;
        blit(c, mix(x, tx, t), mix(y, ty, t) - Math.sin(Math.PI * t) * 34, mix(s, cs - 1.6, t));
      });
      ctx.imageSmoothingEnabled = true;
      const a = ease((read - 0.55) * 2.6);
      say(`${order} patches to the encoder`, M, 12, a);
      if (a <= 0) return;
      const ox = 730, oy = 540, m = 21;
      const xy = ([fx, fy]: Pt): Pt => [ox + fy * m, oy - fx * m];
      ctx.globalAlpha = a;
      ctx.strokeStyle = soft;
      ctx.lineWidth = 1.5;
      for (const lat of [-1.75, 1.75]) {
        ctx.beginPath();
        for (let s = 0; s <= 23; s++) { const q = xy(roadPoint(k, s, lat)); if (s) ctx.lineTo(...q); else ctx.moveTo(...q); }
        ctx.stroke();
      }
      ctx.fillStyle = ink;
      ctx.beginPath(); ctx.roundRect(ox - 19, oy - 6, 38, 52, 9); ctx.fill();
      const drawn = ease((read - 0.65) * 3) * 20;
      ctx.strokeStyle = "#f47230";
      ctx.lineWidth = 5;
      ctx.lineCap = "round";
      ctx.beginPath(); ctx.moveTo(ox, oy - 6);
      path.forEach((q, i) => { if (i < drawn) ctx.lineTo(...xy(q)); });
      ctx.stroke();
      wps.forEach((q, i) => {
        if (i * 2 > drawn) return;
        ctx.fillStyle = dark ? "#14191f" : "#fff"; ctx.strokeStyle = ink; ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.arc(...xy(q), 5.5, 0, 7); ctx.fill(); ctx.stroke();
      });
      say("Path and speed plan out", 560, 12, a);
      ctx.globalAlpha = a;
      ctx.font = "500 19px 'Overpass Variable', sans-serif";
      say("“Slow down for the pedestrian", M, 520, a);
      say("and follow the road.”", M + 9, 546, a);
      ctx.globalAlpha = 1;
    };

    const size = () => {
      const r = cv.getBoundingClientRect();
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      cv.width = r.width * dpr;
      cv.height = r.height * dpr;
    };
    // Each step rests at its end state while you read it; the change happens between them.
    const stage = (t: number) => {
      const x = t * 4;
      const i = Math.min(3, Math.floor(x));
      return still ? i + 0.999 : i + clamp((x - i) * 1.55);
    };
    const update = () => {
      const t = scrollYProgress.get();
      setStep(Math.min(3, Math.floor(t * 4)));
      draw(Math.min(3.999, stage(t)));
    };
    size();
    update();
    document.fonts.ready.then(update);
    const off = scrollYProgress.on("change", update);
    const ro = new ResizeObserver(() => { size(); update(); });
    ro.observe(cv);
    return () => { off(); ro.disconnect(); };
  }, [scrollYProgress, dark, still]);

  const go = (i: number) => {
    const r = root.current!.getBoundingClientRect();
    const span = r.height - window.innerHeight;
    window.scrollTo({ top: window.scrollY + r.top + span * ((i + 0.8) / 4), behavior: still ? "auto" : "smooth" });
  };

  return (
    <section id="how" ref={root} className="relative h-[420vh] bg-sunken" aria-labelledby="how-h">
      <div className="sticky top-0 flex h-svh min-h-[36rem] items-center overflow-hidden py-6">
        <div className="wrap grid items-center gap-6 md:grid-cols-[21rem_1fr] md:gap-14">
          <div>
            <h2 id="how-h" className="text-headline font-bold">From pixels to a plan</h2>
            <ol className="mt-5 md:mt-8">
              {STEPS.map((s, i) => (
                <li key={s.name} className={i === step ? "" : "max-md:hidden"}>
                  <button type="button" onClick={() => go(i)} aria-current={i === step ? "step" : undefined} className="group grid w-full grid-cols-[1.5rem_1fr] py-2 text-left md:py-2.5">
                    <span className={`mt-1 size-3 rounded-patch transition-colors duration-150 ${i <= step ? "bg-accent" : "bg-fill-2"}`} />
                    <span>
                      <span className={`block text-body font-semibold ${i === step ? "text-ink" : "text-ink-2"}`}>{s.name}</span>
                      <span className="grid transition-[grid-template-rows] duration-300 ease-in-out" style={{ gridTemplateRows: i === step ? "1fr" : "0fr" }}>
                        <span className={`overflow-hidden text-ui text-ink-2 transition-opacity duration-200 ${i === step ? "opacity-100" : "opacity-0"}`}>
                          <span className="block pt-1 pb-2">{s.text}</span>
                        </span>
                      </span>
                    </span>
                  </button>
                </li>
              ))}
            </ol>
          </div>
          <canvas ref={canvas} role="img" aria-label={`Diagram, step ${step + 1} of 4. ${STEPS[step].name}: ${STEPS[step].text}`} className="aspect-[5/3] w-full" />
        </div>
      </div>
    </section>
  );
}
