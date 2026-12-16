#!/usr/bin/env python3
"""Overlay M3's region grid, command prior, hazard boxes and (optionally) policy decisions on frames.

Use it on the workstation to check the camera geometry against real SimLingo frames before trusting
the small-hazard recall numbers (design.md D.1, D.8): projected pedestrian boxes must sit on the
pedestrians and the prior's road band on the road.

    # real frames (M5 extraction + boxes from scripts/m3_extract_boxes.py)
    python scripts/m3_visualize_prior.py --csv data/simlingo_index/phase0_sample_1000.csv \
        --data-root data/m5_extracted --n 8 --out results/m3_geometry_check.png
    # synthetic scenes (CPU), with a trained policy
    python scripts/m3_visualize_prior.py --synthetic --n 4 --checkpoint results/m3_synth/policy.pt --rho 0.5
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from drivesplit.policy.command_prior import build_command_prior, dist_to_command_from_target
from drivesplit.policy.geometry import SIMLINGO_CANVAS_WH, SIMLINGO_GRID

W, H = SIMLINGO_CANVAS_WH
COLOURS = {"pedestrian": (255, 60, 60), "traffic_light": (60, 220, 60), "stop_sign": (255, 200, 0), "walker": (255, 60, 60)}


def draw(img: np.ndarray, prior: np.ndarray, hazards: list, keep: Optional[np.ndarray], title: str) -> np.ndarray:
    out = img.copy()
    g = SIMLINGO_GRID
    heat = cv2.resize(prior.reshape(g.rows, g.cols).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    tint = np.zeros_like(out)
    tint[..., 2] = (heat * 255).astype(np.uint8)
    out = cv2.addWeighted(out, 1.0, tint, 0.35, 0)
    for r in range(g.rows):
        for c in range(g.cols):
            x0, y0 = c * W // g.cols, r * H // g.rows
            x1, y1 = (c + 1) * W // g.cols, (r + 1) * H // g.rows
            merged = keep is not None and not keep[r * g.cols + c]
            cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (90, 90, 90) if merged else (255, 255, 255), 1)
            if merged:
                cv2.line(out, (x0, y0), (x1 - 1, y1 - 1), (90, 90, 90), 1)
    for hz in hazards:
        u0, v0, u1, v1 = hz.box
        cat = getattr(hz, "category", getattr(hz, "cls", ""))
        col = COLOURS.get(cat, (255, 255, 255))
        cv2.rectangle(out, (int(u0 * W), int(v0 * H)), (int(u1 * W), int(v1 * H)), col, 2)
    cv2.putText(out, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--csv")
    ap.add_argument("--data-root")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--mode", default="exact")
    ap.add_argument("--out", default="results/m3_geometry_check.png")
    args = ap.parse_args()

    policy = None
    if args.checkpoint:
        from drivesplit.policy.checkpoint import load_checkpoint

        policy, _ = load_checkpoint(args.checkpoint)
    panels: List[np.ndarray] = []
    if args.synthetic:
        from drivesplit.policy.synthetic import generate_frame

        items = []
        for i in range(args.n):
            f = generate_frame(i, 7)
            items.append((f.image, f.speed, f.command, f.dist_to_command, f.hazards, f.frame_id))
    else:
        from drivesplit.causal.adapters.simlingo_adapter import load_rgb_cropped
        from drivesplit.causal.data import Phase0FrameSource
        from drivesplit.policy.hazards import boxes_path_for_rgb, frame_hazards, load_boxes

        items = []
        for rec in Phase0FrameSource(args.csv, args.data_root, limit=args.n):
            img = cv2.resize(load_rgb_cropped(rec.rgb_path), (W, H), interpolation=cv2.INTER_AREA)
            bp = boxes_path_for_rgb(rec.rgb_path)
            hz = frame_hazards(load_boxes(bp)) if bp.is_file() else []
            items.append((img, rec.speed, rec.command, dist_to_command_from_target(rec.target_point), hz, rec.frame_id))
    for img, speed, cmd, dist, hz, fid in items:
        prior = build_command_prior(speed, cmd, dist)
        keep = None
        if policy is not None:
            import torch

            from drivesplit.policy.synthetic import frame_to_canvas_tensor

            with torch.no_grad():
                tok, hw = policy.encoder(frame_to_canvas_tensor(img))
                out = policy(tok, rho=args.rho, v_ego_mps=speed, command=int(cmd), prior=torch.as_tensor(prior)[None], grid_hw=hw)
                keep = policy.decide(out, args.rho, mode=args.mode)[0].numpy()
        title = f"{fid} cmd={cmd} v={speed:.1f}" + (f" d={int(dist)}" if dist is not None else "")
        panels.append(draw(img, prior, hz, keep, title))
    rows = [np.concatenate(panels[i:i + 2], axis=1) if i + 1 < len(panels) else
            np.concatenate([panels[i], np.zeros_like(panels[i])], axis=1) for i in range(0, len(panels), 2)]
    sheet = np.concatenate(rows, axis=0)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
