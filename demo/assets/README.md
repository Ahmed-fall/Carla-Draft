# Demo Assets Pipeline (Issue #21)

This folder contains the Issue #21 demo data/assets pipeline. It produces curated frame manifests, SimLingo-compatible image tiles/thumbnails, M2 selection overlays (from actual runtime records), and an idempotent local demo import.

## Scope

- **In scope:** frame selection, image/thumbnail/tile generation, overlay export from real M2 selection records, local import/provenance, manifests, tests.
- **Out of scope:** live GPU inference, backend API implementation, frontend UI.

## Prerequisites

- Python 3.11+ (project env).
- Pillow (`PIL`) and numpy available.
- Canonical SimLingo preprocessing code available (`third_party/simlingo/simlingo_training/utils/internvl2_utils.py`) for pixel/tensor-equivalence validation.
- Real inputs for real-data acceptance:
  - `data/simlingo_index/phase0_sample_1000.csv`
  - `data/index/m6/m6_junction_500.csv`
  - SimLingo archives or extracted frame root
  - Actual M2 runtime selection records/comparison JSON (e.g. `results/m2_comparison/comparison_100.json` or equivalent)
  - `results/experiment_log.csv`, `docs/m6/phase0_10000_profiling.md` (optional but expected)

## Canonical preprocessing (important)

Tile generation uses the canonical SimLingo implementation (`dynamic_preprocess` / `build_transform` from `internvl2_utils.py`).
A non-canonical alternative is **not acceptable** because dimensions match; it must prove pixel/tensor equivalence against the canonical implementation before acceptance.

## Commands (authoritative 4-step)

```bash
# 1) Select 40 curated frames (seed 42)
python demo/assets/pick_frames.py \
  --phase0-csv data/simlingo_index/phase0_sample_1000.csv \
  --m6-csv data/index/m6/m6_junction_500.csv \
  --out demo/data/selected_frames.json \
  --seed 42 --count 40

# 2) Build original + 2x448x448 tiles + 320px thumbnails
python demo/assets/build_images.py \
  --manifest demo/data/selected_frames.json \
  --archives <SIMLINGO_ARCHIVES_DIR> \
  --out-dir demo/data/static \
  --thumbnail-width 320

# 3) Export M2 overlays from ACTUAL runtime selection records (no fabrication)
python scripts/export_m2_selection_overlays.py \
  --comparison <M2_COMPARISON_JSON_WITH_SELECTION_RECORDS> \
  --output-dir demo/data/static/overlays \
  --samples-per-budget 1 \
  --overlay-manifest demo/data/overlay_manifest.json

# 4) Idempotent local import (missing metrics => pending/missing_source)
python demo/assets/import_data.py \
  --frame-manifest demo/data/selected_frames.json \
  --image-manifest demo/data/image_manifest.json \
  --overlay-manifest demo/data/overlay_manifest.json \
  --metrics results/experiment_log.csv \
  --m6-profiling docs/m6/phase0_10000_profiling.md \
  --db demo/data/demo.sqlite \
  --schema-mode local
```

## Issue shorthand (3-command shape)

Issue text states:
```bash
python demo/assets/pick_frames.py && python demo/assets/build_images.py && python demo/assets/import_data.py
```
This is supported as a wrapper flow only when required inputs/defaults are present. The 4-step command is authoritative because overlay export is a separate required deliverable and may need explicit M2 record paths.

## Outputs

- `demo/data/selected_frames.json` (frame manifest + validation/provenance)
- `demo/data/static/original/*.jpg` (1024x512)
- `demo/data/static/tiles/*_tile_{0,1}.png` (448x448)
- `demo/data/static/thumbnails/*.jpg` (320px wide)
- `demo/data/image_manifest.json`
- `demo/data/static/overlays/*.svg` (real selection records only)
- `demo/data/overlay_manifest.json` (when requested)
- `demo/data/demo.sqlite` (local canonical schema)
- `demo/data/import_report.json`

## Tests

```bash
python -B -m pytest -q tests/test_demo_frame_selection.py tests/test_demo_simlingo_preprocess.py tests/test_demo_build_images.py tests/test_demo_overlay_export.py tests/test_demo_import_idempotent.py tests/test_m2_optimization_reporting.py
```

## Troubleshooting

- **Missing Phase0/M6 CSVs:** Phase 1B/real acceptance is blocked. Phase 1A fixture tests still run.
- **Missing SimLingo archives/extracted frames:** `build_images.py` fails with the missing frame/member path. Provide `--archives` or `--extracted-root`.
- **Canonical preprocess import fails (torch/torchvision):** wrapper may load canonical `dynamic_preprocess` source-extracted function for tile layout equivalence; full tensor normalization equivalence requires an env that can import canonical module dependencies.
- **No selection records:** overlay export fails loudly (by design) to prevent fabricated overlays.
- **Missing metrics/profile:** importer records `pending`/`missing_source` rows; it does not fabricate values.
- **Idempotency:** rerunning import updates same keys (no duplicate logical rows).

## Provenance

Manifests include source paths, selection params, git commit, and timestamps. DB rows store source git commit and source file references where applicable.
