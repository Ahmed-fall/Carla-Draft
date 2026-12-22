# DriveSPLIT Replay Demo (Issue #21 integration)

This integration worktree runs a **local replay demo** using the real Issue #21 assets (40 curated frames, 80 tiles, 80 M2 SVG overlays) with **no GPU** and **no live model inference**.

## What is real in this demo
- 40 curated frames from `demo/data/selected_frames.json` (real manifest).
- 40 original camera images, 80 tiles (2/frame), 40 thumbnails from `demo/data/generated/static/`.
- 80 real M2 SVG overlays from `demo/data/generated/m2_overlays_40_rho_0.7/` (frame-linked by tile/rho).
- Real M6 profiling source (`docs/m6/phase0_10000_profiling.md`) imported into backend profile endpoint.
- Real experiment metrics source is present (`results/experiment_log.csv`); per-method grid metrics for this demo are shown as **pending/unavailable** where no real mapped values exist.

## What is not available (honest limitations)
- **Predictions/interventions are unavailable** for these 40 selected frames (no matching precomputed records). The UI shows this explicitly; it does not fabricate outputs.
- **Per-method ADE/FDE/SR/CIS grid metrics** are pending/unavailable for this imported replay set (no fake values).
- **Command 5** coverage is missing in the available source selection (documented in project artifacts).
- M6 profiling source provides vision/total timing; prefill/decode/action split is not available in that source and is shown as unavailable (not 0).
- Overlay source git commit may be unknown in source metadata; provenance is preserved as-is.

## 1) Build backend-compatible demo DB + static layout (real assets)
From repo root:

```powershell
cd "C:\Users\mona mohamed\Downloads\paper\Carla-Draft-issue21-full-demo"
python -m venv .venv_demo
.\.venv_demo\Scripts\python.exe -m pip install -r demo/backend/requirements.txt
.\.venv_demo\Scripts\python.exe demo/backend/import_issue21_assets.py
```

This creates/refreshes:
- `demo/data/demo.db` (backend SQLModel schema)
- `demo/data/static/frames/<frame-slug>/{camera.jpg,tile0.png,tile1.png,thumb.jpg}`
- `demo/data/static/overlays/*.svg`

The importer uses existing generated assets/manifests. It does **not** run model inference.

## 2) Start backend (replay mode)
```powershell
cd "C:\Users\mona mohamed\Downloads\paper\Carla-Draft-issue21-full-demo"
$env:DEMO_DB="demo/data/demo.db"
$env:DEMO_STATIC_DIR="demo/data/static"
$env:DEMO_MODE="replay"
$env:DEMO_CORS_ORIGINS="http://localhost:3000,http://127.0.0.1:3000"
.\.venv_demo\Scripts\python.exe -m uvicorn app.main:create_app --factory --app-dir demo/backend --host 127.0.0.1 --port 8000
```

Health check: `http://127.0.0.1:8000/api/health` (expect `{"status":"ok","mode":"replay",...}`)

## 3) Start frontend (real API)
```powershell
cd "C:\Users\mona mohamed\Downloads\paper\Carla-Draft-issue21-full-demo\demo\frontend"
npm ci
$env:NEXT_PUBLIC_API_URL="http://127.0.0.1:8000"
npm run dev -- --hostname 127.0.0.1 --port 3000
```

Open: `http://127.0.0.1:3000`

## Presentation flow (recommended)
1. **Home**: explain replay mode and real asset counts.
2. **Explore**: browse the 40 real frames.
3. **Frame detail**: show original image + both 448x448 tiles + M2 SVG overlay toggle (tile/rho). Use Prev/Next.
4. **Results**: show imported profile/metrics status and pending states (no fake metrics).
5. **Compare/Lab**: explain predictions/interventions are unavailable for this frame selection (UI states this clearly).

## Verification commands
```powershell
# Backend tests
cd "C:\Users\mona mohamed\Downloads\paper\Carla-Draft-issue21-full-demo"
.\.venv_demo\Scripts\python.exe -m pytest -q demo/backend/tests

# Frontend tests/build
cd "C:\Users\mona mohamed\Downloads\paper\Carla-Draft-issue21-full-demo\demo\frontend"
npm test
$env:NEXT_PUBLIC_API_URL="http://127.0.0.1:8000"; npm run build
```

## Notes
- No GPU required.
- No live model inference required.
- Do not present pending/unavailable values as measured results.
- Existing M2/data worktree files were not modified by this integration; work is in the isolated integration worktree/branch.
