"use client";

import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { API_URL } from "@/lib/api";
import { blockBox, BLOCK } from "@/lib/frame-view";
import { IMAGE, project, SIMLINGO_CAMERA, type Camera, type Pt } from "@/lib/geometry";
import { drawBonnet, drawScene, worldForFrame } from "@/lib/scene";
import { useDark } from "@/lib/use-dark";

export type SceneFrame = { id: string; scenario: string; label: string; k: number };
/** What a camera intervention does to the picture. Drawn here with filters; the model saw the real corruption. */
export type Corruption = "CAM_BLANK" | "DARK" | "FOG_0.7";

/**
 * The camera image. Simulated runs have no camera frames (the dataset's licence keeps them out of the repo), so those
 * draw a street from the frame's own route and scenario. Real runs show the real JPEG.
 */
export function Picture({ frame, src, simulated, width = 1024, corruption, alt }: { frame: SceneFrame; src: string; simulated: boolean; width?: number; corruption?: Corruption; alt: string }) {
  const [failed, setFailed] = useState<string | null>(null);
  const filter = corruption === "DARK" ? "brightness(.28) saturate(.7)" : undefined;
  return (
    <div className="absolute inset-0">
      {corruption === "CAM_BLANK" ? (
        <div role="img" aria-label="A blank image" className="absolute inset-0 bg-[#7b8086]" />
      ) : simulated ? (
        <Drawn frame={frame} width={width} filter={filter} alt={alt} />
      ) : failed === src ? (
        <p className="absolute bottom-3 left-3 z-10 rounded-control bg-surface px-3 pt-2 pb-1.5 text-ui">The camera image didn’t load.</p>
      ) : (
        // Served by the local API at its native 1024 x 512; next/image would only add a proxy hop.
        // eslint-disable-next-line @next/next/no-img-element
        <img src={API_URL + src} alt={alt} width={IMAGE.w} height={IMAGE.h} loading="lazy" onError={() => setFailed(src)} className="absolute inset-0 size-full object-cover" style={{ filter }} />
      )}
      {corruption === "FOG_0.7" && <div className="absolute inset-0 bg-[linear-gradient(#d5dade_35%,#d5dadecc_55%,#d5dade55)] opacity-85" />}
    </div>
  );
}

function Drawn({ frame, width, filter, alt }: { frame: SceneFrame; width: number; filter?: string; alt: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const dark = useDark();
  const { id, scenario, label, k } = frame;
  useEffect(() => {
    const c = ref.current!;
    const draw = () => {
      const s = width / IMAGE.w;
      const cam: Camera = { ...SIMLINGO_CAMERA, w: IMAGE.w * s, h: IMAGE.h * s, f: SIMLINGO_CAMERA.f * s, cx: SIMLINGO_CAMERA.cx * s, cy: SIMLINGO_CAMERA.cy * s };
      c.width = cam.w;
      c.height = cam.h;
      const ctx = c.getContext("2d")!;
      drawScene(ctx, cam, worldForFrame({ id, scenario, label, k }), dark);
      drawBonnet(ctx, cam.w, cam.h, dark);
    };
    // Forty of these share the explorer: draw each one when it comes near the screen.
    const io = new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) return;
      io.disconnect();
      draw();
    }, { rootMargin: "300px" });
    io.observe(c);
    return () => io.disconnect();
  }, [id, scenario, label, k, width, dark]);
  return <canvas ref={ref} role={alt ? "img" : undefined} aria-label={alt || undefined} aria-hidden={!alt || undefined} className="absolute inset-0 size-full bg-fill" style={{ filter }} />;
}

/** A trajectory on the road, `half` metres either side, as an SVG path on the 1024 x 512 image. */
function ribbon(path: readonly Pt[], half: number) {
  const left: Pt[] = [];
  const right: Pt[] = [];
  path.forEach(([x, y], i) => {
    const [px, py] = i ? path[i - 1] : [0, 0];
    const d = Math.hypot(x - px, y - py) || 1;
    const [nx, ny] = [-(y - py) / d, (x - px) / d];
    const l = project(SIMLINGO_CAMERA, x - nx * half, y - ny * half);
    const r = project(SIMLINGO_CAMERA, x + nx * half, y + ny * half);
    if (l && r) {
      left.push(l);
      right.push(r);
    }
  });
  if (left.length < 2) return "";
  return `M${[...left, ...right.reverse()].map((p) => `${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join("L")}Z`;
}

type OverlayProps = {
  mask?: readonly boolean[] | null;
  showCrop?: boolean;
  path?: readonly Pt[] | null;
  color?: string;
  hover?: number | null;
  onHover?: (block: number | null) => void;
};

/** Everything drawn over the camera, in image pixels: the block grid, the cropped rows and the planned path. */
export function Overlay({ mask, showCrop, path, color = "var(--c-accent)", hover, onHover }: OverlayProps) {
  const id = useId();
  const blocks = useMemo(() => Array.from({ length: 128 }, (_, i) => blockBox(i)), []);
  const band = useMemo(() => (path ? ribbon(path, 0.85) : ""), [path]);
  const pick = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const col = Math.floor(((e.clientX - r.left) / r.width) * 16);
    const row = Math.floor((((e.clientY - r.top) / r.height) * IMAGE.h) / BLOCK.h);
    onHover!(row >= 0 && row < 8 && col >= 0 && col < 16 ? (col >= 8 ? 64 : 0) + row * 8 + (col % 8) : null);
  };
  return (
    <svg
      viewBox={`0 0 ${IMAGE.w} ${IMAGE.h}`}
      className="absolute inset-0 size-full"
      onPointerMove={onHover && mask ? pick : undefined}
      onPointerLeave={onHover ? () => onHover(null) : undefined}
      aria-hidden
    >
      <defs>
        <pattern id={`${id}h`} width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="2.5" height="9" fill="#fff" opacity=".3" />
        </pattern>
      </defs>
      {band && <path d={band} fill={color} opacity=".82" stroke="#fff" strokeOpacity=".7" strokeWidth="2" />}
      {mask && (
        <g data-testid="mask">
          {blocks.map(({ x, y, tile, row, col }, i) => (
            <g key={i} data-block={`${tile},${row},${col}`} data-merged={mask[i]} transform={`translate(${x} ${y})`}>
              <g className="transition-opacity duration-150" style={{ opacity: mask[i] ? 1 : 0 }}>
                <rect width={BLOCK.w} height={BLOCK.h} fill="#0b1016" opacity=".58" />
                <rect width={BLOCK.w} height={BLOCK.h} fill={`url(#${id}h)`} />
                <rect x=".5" y=".5" width={BLOCK.w - 1} height={BLOCK.h - 1} fill="none" stroke="#fff" strokeOpacity=".22" />
              </g>
              <path
                className="transition-opacity duration-150"
                style={{ opacity: mask[i] ? 0 : 1 }}
                d={`M0 0H${BLOCK.w}V${BLOCK.h}H0ZM${BLOCK.w / 2} 0V${BLOCK.h}M0 ${BLOCK.h / 2}H${BLOCK.w}`}
                fill="none" stroke="#fff" strokeOpacity=".62" strokeWidth="1.5"
              />
            </g>
          ))}
          <path d={`M512 0V${IMAGE.kept}`} stroke="#fff" strokeWidth="3" />
        </g>
      )}
      {mask && hover != null && (
        <rect x={blocks[hover].x} y={blocks[hover].y} width={BLOCK.w} height={BLOCK.h} fill="none" stroke="var(--c-accent)" strokeWidth="5" />
      )}
      {showCrop && (
        <g>
          <rect y={IMAGE.kept} width={IMAGE.w} height={IMAGE.h - IMAGE.kept} fill="#0b1016" opacity=".72" />
          <path d={`M0 ${IMAGE.kept}H${IMAGE.w}`} stroke="#fff" strokeWidth="2" strokeDasharray="10 8" />
        </g>
      )}
    </svg>
  );
}

export function Stage({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <div className={`relative aspect-[2/1] w-full overflow-hidden rounded-panel bg-fill outline-1 -outline-offset-1 outline-ink/10 ${className}`}>{children}</div>;
}
