"use client";

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { API_URL, type FrameDetail, type Overlay } from "@/lib/api";

export function RealAssets({ frame }: { frame: FrameDetail }) {
  // Real-asset panel is for the live replay API (Issue #21). In bundled/mock mode
  // there is no backend/static asset server, so skip to avoid broken requests.
  if (!API_URL) return null;
  return <RealAssetsInner frame={frame} />;
}

function RealAssetsInner({ frame }: { frame: FrameDetail }) {
  const [tile, setTile] = useState<0 | 1>(0);
  const [showOverlay, setShowOverlay] = useState(true);
  const overlays = useQuery({
    queryKey: ["overlays", frame.id],
    queryFn: async () => {
      const r = await fetch(`${API_URL}/api/overlays?frame_id=${encodeURIComponent(frame.id)}`);
      if (!r.ok) throw new Error(`overlays ${r.status}`);
      return (await r.json()) as Overlay[];
    },
  });
  const ovs = (overlays.data ?? []).filter((o) => o.tile === tile);
  const rhoValues = Array.from(new Set((overlays.data ?? []).map((o) => o.rho))).sort((a, b) => b - a);
  const [rho, setRho] = useState<number | null>(null);
  const selectedRho = rho ?? rhoValues[0] ?? null;
  const ov = ovs.find((o) => o.rho === selectedRho) ?? ovs[0] ?? null;
  const tileUrl = tile === 0 ? frame.tile_urls[0] : frame.tile_urls[1];

  return (
    <section className="mt-12 border-t border-line pt-8" aria-labelledby="real-assets">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-ui text-ink-2">Issue #21 real replay assets</p>
          <h2 id="real-assets" className="text-title font-semibold">Original frame, 448x448 tiles, and M2 SVG overlays</h2>
          <p className="mt-1 text-ui text-ink-2">Overlays are M2 selection artifacts from source records (not model predictions).</p>
        </div>
        <div className="flex flex-wrap gap-2 text-ui">
          <label className="flex items-center gap-2">Tile
            <select className="rounded-control border border-line bg-surface px-2 py-1" value={tile} onChange={(e) => setTile(Number(e.target.value) as 0 | 1)}>
              <option value={0}>Tile 0 (left)</option>
              <option value={1}>Tile 1 (right)</option>
            </select>
          </label>
          <label className="flex items-center gap-2">Overlay rho
            <select className="rounded-control border border-line bg-surface px-2 py-1" value={selectedRho ?? ""} onChange={(e) => setRho(Number(e.target.value))}>
              {rhoValues.length === 0 && <option value="">No overlays</option>}
              {rhoValues.map((r) => <option key={r} value={r}>{r}</option>)}
            </select>
          </label>
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={showOverlay} onChange={(e) => setShowOverlay(e.target.checked)} /> Show overlay
          </label>
        </div>
      </div>

      <div className="mt-5 grid gap-6 lg:grid-cols-2">
        <div>
          <p className="mb-2 text-ui font-semibold">Original camera image</p>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={`${API_URL}${frame.image_url}`} alt="Original camera frame" className="w-full rounded-panel border border-line bg-fill" loading="lazy" />
          <p className="mt-2 text-ui text-ink-2 break-all">Frame ID: {frame.id}</p>
        </div>
        <div>
          <p className="mb-2 text-ui font-semibold">Tile {tile} (448x448) {showOverlay && ov ? `+ overlay rho ${ov.rho}` : ""}</p>
          <div className="relative overflow-hidden rounded-panel border border-line bg-fill" style={{ aspectRatio: "1 / 1" }}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={`${API_URL}${tileUrl}`} alt={`Tile ${tile}`} className="absolute inset-0 h-full w-full object-contain" loading="lazy" />
            {showOverlay && ov && (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={`${API_URL}${ov.svg_url}`} alt={`M2 overlay tile ${tile} rho ${ov.rho}`} className="absolute inset-0 h-full w-full object-contain" style={{ mixBlendMode: "multiply" }} loading="lazy" />
            )}
          </div>
          <div className="mt-2 text-ui text-ink-2">
            <div>Tile URL: <span className="break-all">{tileUrl}</span></div>
            <div>Overlay: {ov ? <span className="break-all">{ov.svg_url}</span> : "No overlay for this tile/rho"}</div>
            <div>Overlays loaded: {overlays.data?.length ?? 0} (expected 2 for this frame)</div>
          </div>
        </div>
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <div>
          <p className="mb-2 text-ui font-semibold">Tile 0 preview</p>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={`${API_URL}${frame.tile_urls[0]}`} alt="Tile 0" className="w-full max-w-[320px] rounded-panel border border-line bg-fill" loading="lazy" />
        </div>
        <div>
          <p className="mb-2 text-ui font-semibold">Tile 1 preview</p>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={`${API_URL}${frame.tile_urls[1]}`} alt="Tile 1" className="w-full max-w-[320px] rounded-panel border border-line bg-fill" loading="lazy" />
        </div>
      </div>
    </section>
  );
}
