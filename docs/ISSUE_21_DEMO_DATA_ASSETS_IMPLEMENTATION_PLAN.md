# Issue #21 — Demo Data & Assets Pipeline (Execution Plan)

**Status:** Execution-ready with documented assumptions/blockers (no code/data changes made by this plan task)  
**Issue:** #21 Demo data and assets pipeline  
**Target branch (requested):** `m2/demo-data`  
**Plan file:** `docs/ISSUE_21_DEMO_DATA_ASSETS_IMPLEMENTATION_PLAN.md`  
**Date:** 2026-12-21  
**Repo:** `<repo-root>`

---

## 0. Review outcome (this task)

- **Technical review result:** PASS with managed assumptions/blockers. The original Issue #21 proposal is implementable if the missing source artifacts/schema contracts are confirmed (see §8, §12).
- **Main corrections / clarifications applied to the original proposal:**
  1. **Canonical image preprocessing is code, not prose.** The issue text states “cut bottom 153 px…” but the verified SimLingo preprocessing implementation (`third_party/simlingo/simlingo_training/utils/internvl2_utils.py:179-286`, called by `third_party/simlingo/simlingo_training/dataloader/datamodule.py:18,262`) performs dynamic aspect-ratio tiling (`dynamic_preprocess`) + `build_transform` (RGB/BICUBIC resize to 448, ToTensor, ImageNet normalize) and, for a 1024x512 image with `max_num=2`, yields a 2x1 grid resized to 896x448 then split into two 448x448 tiles. The plan makes the **code path** authoritative and requires an equivalence test; the “153 px crop” text is treated as **NEEDS CONFIRMATION** against the real SimLingo camera pipeline.
  2. **Do not confuse adapters.** `drivesplit/vision/simlingo_input_adapter.py` is a 6D tensor-layout adapter (`[BS,T,NP,C,H,W] -> [BS*T*NP,C,H,W]`), not an image crop/resize/tile generator. Image tiling must reuse `simlingo_training.utils.internvl2_utils` (or a thin wrapper that calls it).
  3. **No demo implementation exists on the inspected branch.** `demo/` is missing; target branch `m2/demo-data` does not exist locally/remotely. Plan includes explicit branch/worktree setup as Phase 0.
  4. **Selection overlay exporter is missing.** `scripts/export_m2_selection_overlays.py` was not found; however `drivesplit/vision/selection.py` provides reusable selection geometry (`SelectionResult`: token row/col/height/width in fine-14 grid units, patch size, summary). Overlay export must consume *actual runtime selection records* and use this geometry contract; no manual/fabricated masks.
  5. **Source frame-extraction logic exists on another branch, not current.** `scripts/m5_extract_frames.py` and `drivesplit/causal/data.py` exist on `origin/m1/m6-ownership` (read-only verified) but not on current branch; plan reuses them by porting/copying with minimal adaptation and provenance, not by reimplementing.
  6. **DB schema cannot be invented.** No demo backend schema found in repo. Plan defines an import contract/interface, a local canonical SQLite/JSON import schema proposal marked ASSUMPTION, and a schema-adapter layer so Moamen’s actual backend schema can be mapped without rewriting pipeline logic.
  7. **Missing metrics are `pending`, never fabricated.** Plan adds explicit status fields and tests.
  8. **Rebuild command includes overlay export in dependency order** (the issue lists 3 commands; overlay export is inserted as a required step and documented).
**Focused consistency review (this update):**
- Preserved Issue #21 overlay exporter interface as scripts/export_m2_selection_overlays.py (documented args kept; internal module/wrapper allowed only as compatible implementation detail).
- Reconciled asset layout to Issue-specified demo/data/static/ (original/, 	iles/, 	humbnails/, overlays/); removed invented URL contract fields and marked backend/frontend URL mapping as NEEDS CONFIRMATION.
- Clarified Phase 0 vs Phase 1: Phase 1A scaffolding/pure selection logic/synthetic fixture tests can proceed without real datasets; Phase 1B real frame selection and acceptance require actual Phase0/M6 CSVs.
- Removed any acceptance-by-dimensions-only PIL fallback; canonical SimLingo implementation is authoritative and any alternative requires pixel/tensor equivalence proof before acceptance.

---

## 1. Scope and boundaries

### 1.1 Owned by this task (Issue #21)
- Curated 40-frame selection manifest (deterministic, seed=42) from Phase0 + M6 sources.
- Asset generation pipeline: original 1024x512 camera image, SimLingo-preprocessed 448x448 tiles (2), 320px thumbnails.
- M2 selection overlay generation from actual runtime selection records (SVG/PNG assets + metadata).
- Demo data import pipeline (frames, overlays, metrics, grid summaries, M6 profiling) with provenance and idempotency.
- Tests, validation, and reproducible rebuild documentation.

### 1.2 Explicitly out of scope
- Live inference/GPU runtime in demo (feature-flagged, not this pipeline’s responsibility).
- Backend API endpoint implementation (Moamen) except providing schema-compatible import artifacts / adapter contract.
- Frontend UI implementation (Nour) except honoring frozen URL/data contracts.
- Re-running M2 training/benchmarking to create new results (use existing actual records/artifacts).
- Modifying CARLA/SimLingo model behavior, M3/M4 policy logic, or unrelated M2 code.
- Modifying protected notebook `notebook078271d109.ipynb` or unrelated dirty files.

### 1.3 Dependencies / owners
| Dependency | Owner | Needed for | Status |
|---|---|---|---|
| `m2/demo-data` branch creation / base decision | repo owner / Mohab | safe implementation workspace | **BLOCKER (process)** |
| Phase0/M6 source CSVs and/or SimLingo archives | data owner / repo artifacts | frame selection + image extraction | **BLOCKER (data availability in workspace)** |
| Actual M2 runtime selection records / comparison_100.json / ZIP contents | M2 results owner | real overlays + metrics | **BLOCKER for real overlays/metrics** |
| Canonical SimLingo preprocessing behavior confirmation (153px prose vs code) | SimLingo/M2 owner | acceptance signoff on “exact transformation” | **NEEDS CONFIRMATION** (code is verifiable; prose may be stale) |
| Backend demo DB schema / import contract | Moamen | final DB import target | **NEEDS CONFIRMATION** (adapter planned) |
| Frontend asset/API expectations (URLs/fields) | Nour | final field naming/paths | **NEEDS CONFIRMATION** (contract frozen by issue + adapter) |

### 1.4 Frozen contracts (must not be reinvented)
- Issue #21 acceptance command shape: `python demo/assets/pick_frames.py && python demo/assets/build_images.py && python demo/assets/import_data.py` (overlay export added in-order; documented).
- Frame count = 40, seed = 42, include all required commands/scenarios, 3–4 stopped frames, hazard examples, include right-turn/junction frames from M6 because Phase0 lacks right turns.
- Image outputs: original camera 1024x512; two 448x448 tiles; 320px thumbnails; preprocessing must match actual SimLingo implementation.
- Overlays from actual M2 runtime selection records only; no fabricated masks.
- Metrics missing => `pending` (never fabricated). Provenance includes source files + git commit.
- Imports idempotent.

---

## 2. Current verified repository state (read-only audit)

**VERIFIED (2026-12-21):**
- Current branch: `feature/self-contained-drivesplit-simlingo` tracking `origin/feature/self-contained-drivesplit-simlingo`.
- HEAD: `c3ed35d` “Fix adaptive compaction batch test loss-mask expectation”.
- Working tree dirty/untracked (protected): modified `tests/test_m2_sparse_encoder.py`; untracked `DRIVESPLIT_COMPLETE_PROJECT_AUDIT.md`, `TECHNICAL_DESIGN_REPORT_M2.md`, `notebook078271d109.ipynb`, `tests/test_m2_rgb_only_forward_feasibility.py`.
- `m2/demo-data` branch: not found locally or remotely.
- `demo/`: missing.
- Requested inputs missing in workspace: `data/simlingo_index/phase0_sample_1000.csv`, `data/index/m6/m6_junction_500.csv`, `dist/DriveSPLIT-M2-optimized-v3-results.zip`, `docs/m6/phase0_10000_profiling.md`, `results/m2_comparison/comparison_100.json`.
- Present: `results/experiment_log.csv` (header only; includes `git_commit`, `git_dirty`, metrics columns), `docs/m2_patch28_mlp1_adapter.md`.
- Existing reusable code (current branch):
  - `drivesplit/vision/selection.py` — deterministic quadtree selection + `SelectionResult` geometry/summary (`:50-60`, `:79-105`, `:285-314`).
  - `drivesplit/vision/simlingo_input_adapter.py` — 6D tensor layout adapter only, no image crop/resize (`:1-16`, `:118-182`).
  - `third_party/simlingo/simlingo_training/utils/internvl2_utils.py` — canonical image preprocessing (`preprocess_image_batch` `:179-214`, `build_transform` `:217-225`, `dynamic_preprocess` `:242-278`).
  - `third_party/simlingo/simlingo_training/dataloader/datamodule.py:18,262` — real call site.
- Existing reusable code (other ref, read-only): `origin/m1/m6-ownership:scripts/m5_extract_frames.py` and `origin/m1/m6-ownership:drivesplit/causal/data.py` (streaming read-only extraction, `member_paths_for`, `Phase0FrameSource`).
- Not found: `scripts/export_m2_selection_overlays.py`, `drivesplit/causal/adapters/simlingo_adapter.py`, `docs/m2_optimization_report.md`, `docs/EXPERIMENTAL_HANDOFF.md`, demo DB/importer.

---

## 3. Architecture

### 3.1 Component flow

```text
Phase0 CSV + M6 CSV (authoritative frame candidates)
        │
        ▼
pick_frames.py  (seed=42, coverage rules)
        │  emits curated manifest (JSON/CSV) + provenance
        ▼
extract/read source camera frames (SimLingo archives or existing extracted frames)
        │
        ▼
build_images.py
  - copy/normalize original camera image => 1024x512
  - apply canonical SimLingo preprocess (internvl2_utils) => two 448x448 tiles
  - generate 320px thumbnail
  - emit image manifest + checksums
        │
        ▼
export_overlays.py (separate command, dependency-ordered)
  - read actual M2 runtime selection records (comparison_100 / run records)
  - map record -> SelectionResult-like geometry
  - render SVG overlays for requested rho/sample/tile coverage
  - emit overlay manifest + provenance
        │
        ▼
import_data.py
  - validate manifests + source files
  - map to demo DB schema (Moamen contract / adapter)
  - upsert frames/assets/overlays/metrics/profile/grid summaries
  - mark missing metrics as pending
  - record source files + git commit + generated_at
        │
        ▼
Demo DB / static assets
        │
        ▼
Backend API (Moamen) → Frontend (Nour) replay UI
```

### 3.2 Authoritative sources (no fabrication)

| Output | Authoritative source | Notes |
|---|---|---|
| Frame selection | `phase0_sample_1000.csv` + `m6_junction_500.csv` rows; deterministic selector | Manifest stores source CSV path + row key/index. |
| Original camera image | SimLingo dataset member `data/.../rgb/<frame>.jpg` (from archive or extracted dir) | Read-only; never modify archives. |
| 448x448 tiles | Output of canonical SimLingo preprocess (`internvl2_utils.preprocess_image_batch`/`dynamic_preprocess`/`build_transform`) on selected image | Equivalence test required. |
| Thumbnail | Derived from original camera image (320px width, aspect preserved or explicitly specified) | Document exact rule. |
| Overlay geometry | Actual M2 runtime selection records (JSON/ZIP artifact) | No manual drawing. |
| Metrics/grid/profile | `results/experiment_log.csv`, comparison JSON, M6 profiling doc, ZIP artifacts as available | Missing => `pending`. |
| Provenance | Source manifest + git commit + tool version + timestamps | Stored in DB and sidecar manifest. |

### 3.3 Dependency order (canonical)
1. `pick_frames.py` (no image deps except CSVs)
2. frame extraction/materialization (inside `build_images.py` or explicit helper; read-only archives)
3. `build_images.py` (needs manifest + image sources)
4. `scripts/export_m2_selection_overlays.py` (Issue-specified CLI; needs manifest + actual M2 selection records; independent of thumbnails but depends on frame IDs)
5. `import_data.py` (needs all manifests/assets/metrics sources)

Documented rebuild command (issue-compatible; includes overlay export in dependency order):
```bash
python demo/assets/pick_frames.py && python demo/assets/build_images.py && python scripts/export_m2_selection_overlays.py && python demo/assets/import_data.py
```
**ASSUMPTION (interface compatibility):** Issue #21 states the 3-command rebuild shape as `python demo/assets/pick_frames.py && python demo/assets/build_images.py && python demo/assets/import_data.py`. Because overlay export is a required deliverable, this plan preserves the 3-command shape as a supported wrapper mode (e.g., `build_images.py` or `import_data.py` invokes overlay export when configured) AND documents the explicit 4-step command above as the authoritative/debuggable workflow. The overlay exporter CLI itself remains `scripts/export_m2_selection_overlays.py` per Issue #21.

---

## 4. File-by-file implementation specification

> Paths are relative to repo root unless noted. Files marked **CREATE** are new; **REUSE** are existing and must not be modified except maybe not at all; **PORT/ADAPT** means copy logic from another ref into target branch with minimal changes and provenance.

### 4.1 `demo/assets/__init__.py` (**CREATE**)
- Responsibility: package marker.
- Inputs/outputs: none.

### 4.2 `demo/assets/common.py` (**CREATE**)
- Responsibility: shared path/config/provenance helpers.
- Main functions:
  - `repo_root() -> Path`
  - `git_commit() -> str` / `git_dirty() -> bool` (read-only `git rev-parse`, `git status`)
  - `utc_now_iso() -> str`
  - `load_json(path)` / `write_json_atomic(path, obj)` / `write_csv_atomic(...)`
  - `sha256_file(path) -> str`
  - `ensure_dir(path)`
  - `rel_url(path, base)` for frontend-facing asset URLs
- Inputs: filesystem/git.
- Outputs: normalized metadata dicts.
- Error handling: explicit `FileNotFoundError`/`ValueError` with actionable messages.
- Validation: refuse to write outside `demo/` unless explicitly allowed by arg.

### 4.3 `demo/assets/selection_rules.py` (**CREATE**)
- Responsibility: deterministic frame-selection rules for Issue #21.
- Main functions/classes:
  - `SelectionConfig` (seed=42, target_count=40, required commands/scenarios, stopped range 3-4, hazard rules)
  - `load_phase0_candidates(csv_path) -> DataFrame/list[dict]`
  - `load_m6_candidates(csv_path) -> list[dict]`
  - `select_curated_frames(phase0_rows, m6_rows, config) -> list[FrameSelection]`
  - `validate_selection(frames, config) -> ValidationReport`
- Inputs: Phase0 CSV (`rgb_path, scenario, route, frame, command, decision_lon/lat, speed...` as available), M6 CSV.
- Outputs: selected frame records with stable `frame_id`.
- Dependencies: stdlib/csv/json; optional pandas only if already used (prefer stdlib to avoid dep).
- Key rules (VERIFIED from issue): 40 frames; seed 42; cover all required commands and scenarios; 3-4 stopped frames; hazard examples; include M6 junction frames for right-turn coverage because Phase0 has no right-turn examples.
- **NEEDS CONFIRMATION:** exact “required commands/scenarios” enum list and hazard definition. Plan default: derive commands/scenarios from source data + issue text (commands 1-6 or dataset command IDs; scenarios present in sources) and encode as config constants with a validation report that fails loudly if unmet.

### 4.4 `demo/assets/pick_frames.py` (**CREATE**)
- Responsibility: CLI for curated selection.
- CLI args:
  - `--phase0-csv` (default `data/simlingo_index/phase0_sample_1000.csv`)
  - `--m6-csv` (default `data/index/m6/m6_junction_500.csv`)
  - `--out` (default `demo/data/selected_frames.json`)
  - `--seed` (default 42)
  - `--count` (default 40)
  - `--dry-run`
- Output: `demo/data/selected_frames.json` (manifest) + optional CSV.
- Manifest fields (minimum): `frame_id`, `source_dataset` (`phase0`/`m6`), `source_csv`, `source_row_index`/key, `rgb_path`/member path, `scenario`, `route`, `frame`, `command`, `speed`, `is_stopped`, `hazard_tags`, `selection_reason`, `provenance` (git_commit, generated_at_utc, seed).
- Validation: count==40; unique frame IDs; coverage rules satisfied; 3-4 stopped; has hazard examples; has M6 right-turn/junction coverage.
- Error handling: missing CSV => clear message with expected path; rule failure => nonzero exit with report.

### 4.5 `demo/assets/simlingo_preprocess.py` (**CREATE**)
- Responsibility: single source of truth for demo image preprocessing; wraps canonical SimLingo implementation.
- Main functions:
  - `load_simlingo_preprocess()` — imports from `third_party/simlingo/simlingo_training/utils/internvl2_utils.py` (preferred) or vendored fallback path; returns callable(s).
  - `preprocess_camera_image(image: PIL.Image, *, input_size=448, use_global_img=False, max_num=2) -> PreprocessResult`
  - `to_tiles_and_tensor(...)` returning PIL tiles + normalized tensor metadata.
  - `save_original_1024x512(...)`, `save_tile_png(...)`, `make_thumbnail(...)`
- Inputs: PIL image / path.
- Outputs: `PreprocessResult(original_size, processed_tiles_pil, tile_boxes, target_size, pixel_values_shape, normalization_mean/std, transform_name)`.
- **VERIFIED canonical reference:** `third_party/simlingo/simlingo_training/utils/internvl2_utils.py:179-286`.
- **Rule:** canonical SimLingo implementation is authoritative. No reimplementation of resize/crop/math/normalization is accepted on faith.
  - Preferred path: call/wrap the verified canonical implementation (`internvl2_utils.preprocess_image_batch` / `dynamic_preprocess` / `build_transform`).
  - A non-canonical alternative (including a PIL-only path) is **not acceptable** merely because output dimensions match. It may be used only as a temporary implementation detail if it proves **pixel/tensor equivalence** against the canonical SimLingo implementation on the same inputs (including normalization/tensor values where applicable) before acceptance.
  - If torch/torchvision is unavailable in dev, mark the alternative as **UNVERIFIED** until equivalence is proven in an environment that can run the canonical code.
- **NEEDS CONFIRMATION:** issue prose says “cut bottom 153 pixels, resize remaining 1024x359 to 896x448…”; canonical code resizes full image to target aspect grid. Implementation must:
  - produce outputs matching canonical `dynamic_preprocess`/`build_transform` for the real SimLingo settings;
  - record both the issue-prose parameters and actual code parameters in manifest;
  - add an equivalence test against the canonical SimLingo function on a 1024x512 fixture (pixel/tensor-level, not dimensions-only).

### 4.6 `demo/assets/build_images.py` (**CREATE**)
- Responsibility: materialize original/tile/thumbnail assets for selected frames.
- CLI args:
  - `--manifest` (default `demo/data/selected_frames.json`)
  - `--archives` (SimLingo shard dir; optional if extracted dir provided)
  - `--extracted-root` (optional pre-extracted root)
  - `--out-dir` (default `demo/data/static`, Issue-specified static layout)
  - `--thumbnail-width` (default 320)
  - `--max-num` (default 2), `--input-size` (default 448), `--use-global-img` (default false)
  - `--overwrite` (default false)
- Inputs: selected manifest; source rgb JPGs.
- Outputs (Issue-aligned `demo/data/static/` layout):
  - `demo/data/static/original/<frame_id>.jpg` (1024x512)
  - `demo/data/static/tiles/<frame_id>_tile_0.png` / `_tile_1.png` (448x448)
  - `demo/data/static/thumbnails/<frame_id>.jpg` (320px wide)
  - `demo/data/image_manifest.json` (machine-readable manifest; includes file paths and relative static paths)
- Dependencies: `common.py`, `simlingo_preprocess.py`, optional extraction helper.
- Behavior:
  - For each selected frame, resolve source image via manifest `rgb_path`/member path.
  - If extracted file missing and archives provided, extract only needed members using streaming read-only logic (reuse/port `extract_frames`/`member_paths_for` semantics from `origin/m1/m6-ownership:drivesplit/causal/data.py`).
  - Validate original is 1024x512 (or record actual and fail unless explicitly allowed by flag; default fail).
  - Generate tiles via canonical preprocess wrapper.
  - Generate 320px thumbnail from original (preserve aspect).
  - Write checksums and source provenance.
  - Do **not** invent backend/frontend URL contracts; emit path fields that can be mapped by Moamen/Nour's actual static-serving/API contract (NEEDS CONFIRMATION).
- Error handling: missing source frame => fail with frame_id and expected member path; wrong dimensions => fail; partial outputs => atomic per-frame write then manifest.

### 4.7 `demo/assets/frame_extraction.py` (**PORT/ADAPT**)
- Responsibility: read-only extraction of needed SimLingo members.
- Source to reuse: `origin/m1/m6-ownership:drivesplit/causal/data.py` (`member_paths_for`, `extract_frames`, `Phase0FrameSource` patterns) and `scripts/m5_extract_frames.py`.
- Adaptation: place under `demo/assets/` or `drivesplit/demo_data/` with minimal API; keep read-only streaming tar.gz behavior; no full-archive extraction; idempotent.
- **VERIFIED reference lines:** `origin/m1/m6-ownership:drivesplit/causal/data.py:24-36,43-84,86-159`.
- Provenance note in file header: “ported from origin/m1/m6-ownership drivesplit/causal/data.py”.

### 4.8 `scripts/export_m2_selection_overlays.py` (**CREATE** — Issue-specified CLI; preserve interface)
- Responsibility: export M2 selection overlays from actual runtime selection records.
- **Interface rule (VERIFIED requirement from Issue #21):** preserve this script path and its documented arguments as the canonical CLI. If internal logic is split out, implement it in `demo/assets/overlay_export.py` (or similar) and keep `scripts/export_m2_selection_overlays.py` as a thin compatible wrapper that imports/calls it.
- CLI args (issue-documented; preserve names/behavior unless repo evidence requires an additive extension):
  - `--selection-records` (path to JSON/JSONL/dir; required for real run)
  - `--comparison-json` (optional, e.g. `results/m2_comparison/comparison_100.json` or extracted zip path)
  - `--manifest` (`demo/data/selected_frames.json`)
  - `--out-dir` (`demo/data/static/overlays`)
  - `--rhos` (default as required by issue/artifact; e.g. `0.35,0.50,0.65,0.80,1.00`)
  - `--tile-index` / `--all-tiles`
  - (Additive-only extensions allowed if needed: `--record-format`, `--overwrite`; do not break documented args.)
- Inputs: actual M2 runtime selection records containing per-sample/token selection geometry or enough info to reconstruct via `drivesplit.vision.selection.select_multiscale_quadtree`.
- Outputs: SVG files under `demo/data/static/overlays/` + `demo/data/overlay_manifest.json`.
- Rendering rules:
  - Use `SelectionResult` geometry (`token_patch_size`, `token_row/col/height/width` in fine-14 grid units) from `drivesplit/vision/selection.py` contract.
  - No manual mask painting; draw rectangles from recorded selections.
  - Include metadata: frame/sample ID, rho, tile index, source record path, git commit, generation time.
- **BLOCKER/ASSUMPTION:** actual runtime selection records are not present in workspace. Exporter must support a record-format adapter and fail loudly when records missing. A small golden fixture (derived from real schema once available) will be used for tests.

### 4.9 `demo/assets/import_data.py` (**CREATE**)
- Responsibility: idempotent import into demo DB / backend-compatible store.
- CLI args:
  - `--frame-manifest` (`demo/data/selected_frames.json`)
  - `--image-manifest` (`demo/data/image_manifest.json`)
  - `--overlay-manifest` (`demo/data/overlay_manifest.json`)
  - `--metrics` (`results/experiment_log.csv` or comparison JSON)
  - `--m6-profiling` (`docs/m6/phase0_10000_profiling.md`)
  - `--db` (sqlite path or backend DSN; default local `demo/data/demo.sqlite`)
  - `--schema-mode` (`local`|`moamen` adapter name)
  - `--dry-run`
- Inputs: manifests + metrics/profile sources.
- Outputs: populated DB + `demo/data/import_report.json`.
- Behavior:
  - Validate manifests and referenced files exist.
  - Upsert by natural keys (`frame_id`, `overlay_id`, `metric_key/run_id`).
  - Store provenance (`source_file`, `source_row`, `git_commit`, `imported_at_utc`, `generator_version`).
  - Missing metrics => insert/record status `pending` with null value (never 0/ fabricated).
  - Idempotent: second run produces no duplicate rows and same logical content.
- **NEEDS CONFIRMATION:** Moamen’s actual schema. Provide `schema_local.sql` (ASSUMPTION) and adapter interface `DemoSchemaAdapter` for mapping.

### 4.10 `demo/assets/schema_local.sql` (**CREATE, ASSUMPTION**)
- Responsibility: local canonical schema for development/testing until Moamen schema is confirmed.
- Tables (proposed, clearly labeled ASSUMPTION):
  - `frames(frame_id PK, source_dataset, source_csv, source_row_key, scenario, route, frame_index, command, speed, is_stopped, hazard_tags_json, rgb_member_path, original_image_path, thumbnail_path, tile_0_path, tile_1_path,  -- path fields; URL field names mapped by Moamen schema adapter (NEEDS CONFIRMATION) source_git_commit, created_at_utc)`
  - `overlays(overlay_id PK, frame_id FK, rho, tile_index, svg_path,  -- URL field name mapped by Moamen schema adapter (NEEDS CONFIRMATION) source_record_path, sample_id, selection_summary_json, source_git_commit, created_at_utc)`
  - `metrics(metric_id PK, scope, frame_id nullable, run_id, metric_name, metric_value nullable, metric_status CHECK in ('ok','pending','missing_source'), source_file, source_git_commit, notes, created_at_utc)`
  - `profiles(profile_id PK, profile_name, source_file, payload_json, source_git_commit, created_at_utc)`
  - `imports(import_id PK, import_type, source_file, source_git_commit, imported_at_utc, status, details_json)`
- Must include unique constraints supporting idempotent upserts.

### 4.11 `demo/assets/schema_adapter.py` (**CREATE**)
- Responsibility: map canonical manifests to target DB schema.
- Main classes:
  - `DemoSchemaAdapter` protocol/base.
  - `LocalSQLiteAdapter`
  - `MoamenSchemaAdapter` (placeholder; loads field mapping from config; fails with clear TODO if mapping missing)
- Validation: required target fields mapped or explicitly nullable/pending.

### 4.12 `demo/data/` (**CREATE** runtime outputs; only `.gitkeep`/README if needed)
- `selected_frames.json` (generated)
- `image_manifest.json` (generated)
- `overlay_manifest.json` (generated)
- `import_report.json` (generated)
- `demo.sqlite` (generated local)
- Add `.gitignore` rules for generated large binaries if needed; keep manifests small and reviewable (NEEDS CONFIRMATION with repo convention).

### 4.13 `demo/assets/README.md` (**CREATE**)
- Responsibility: operator-facing rebuild instructions, prerequisites, expected outputs, troubleshooting.

### 4.14 `docs/ISSUE_21_DEMO_DATA_ASSETS_IMPLEMENTATION_PLAN.md` (**CREATE** — this file)

### 4.15 Tests (**CREATE**)
- `tests/test_demo_frame_selection.py`
- `tests/test_demo_simlingo_preprocess.py`
- `tests/test_demo_overlay_export.py`
- `tests/test_demo_import_idempotent.py`
- `tests/test_demo_asset_manifest.py` (optional)

### 4.16 Existing files to REUSE (no modification unless bugfix required)
- `third_party/simlingo/simlingo_training/utils/internvl2_utils.py` — canonical preprocessing.
- `drivesplit/vision/selection.py` — selection geometry contract.
- `results/experiment_log.csv` — metrics source schema reference.
- `origin/m1/m6-ownership:drivesplit/causal/data.py` — extraction semantics (port, do not edit in place on other branch).

---

## 5. Phase-by-phase execution order

### Phase 0 - Workspace / branch / input contract confirmation
- **Objective:** establish safe implementation workspace and confirm inputs/contracts.
- **Prerequisites:** none (coordination).
- **Steps:**
  1. Confirm clean base for `m2/demo-data` (recommended: from `main` or agreed integration base; do not carry unrelated dirty files from current branch).
  2. Create `m2/demo-data` branch/worktree (implementation step, not done in planning).
  3. Confirm locations/access for Phase0 CSV, M6 CSV, SimLingo archives/extracted frames, M2 selection records zip/json, profiling doc.
  4. Confirm Moamen schema contract / frontend static-serving expectations or accept local adapter-first approach.
- **Deliverables:** branch exists; input/contract checklist completed.
- **Tests:** N/A (process).
- **DoD:** workspace is safe. Real-data acceptance remains blocked until required real inputs are available; Phase 1 scaffolding/fixture tests may still proceed (see Phase 1).
- **Parallelizable:** schema/contract discussion can run in parallel.
- **Blocks:** real-data execution of Phases 1-5; does **not** block Phase 1 scaffolding + synthetic fixture tests.

### Phase 1 - Frame selection manifest (scaffolding first, real data second)
- **Objective:** deterministic 40-frame manifest logic and CLI, validated first on fixtures, then on real data.
- **Prerequisites:**
  - **Phase 1A (scaffolding/fixtures):** clean workspace/branch recommended (Phase 0 step 1-2). Real datasets NOT required.
  - **Phase 1B (real selection/acceptance):** access to actual `phase0_sample_1000.csv` and `m6_junction_500.csv`.
- **Steps:**
  - **1A:** implement `common.py`, `selection_rules.py`, `pick_frames.py`; encode coverage rules as config; add synthetic fixture CSVs/tests; emit manifest schema/validation report.
  - **1B:** run against real Phase0/M6 CSVs; produce real `demo/data/selected_frames.json`; resolve any real-data coverage gaps per rules.
- **Deliverables:** `demo/assets/pick_frames.py`, selection-rule tests, fixture manifest; real `demo/data/selected_frames.json` only when real CSVs are available.
- **Tests:**
  - **Fixture (can run now, no real datasets):** deterministic output (same seed => same IDs/order); count=40; uniqueness; command/scenario coverage; 3-4 stopped; hazard present; M6 right-turn/junction present; schema/validation behavior.
  - **Real-data acceptance (blocked until real CSVs available):** same checks on actual Phase0/M6 selection output.
- **DoD:**
  - **1A DoD:** fixture tests pass and CLI works on synthetic fixtures.
  - **1B DoD:** command runs on real CSVs and passes validation/acceptance criteria.
- **Important:** do not claim real-data selection acceptance until actual Phase0/M6 CSVs are available and validated.
- **Blocks:** Phase 2/3/4 real-asset generation (manifest required).

### Phase 2 — Image/tile/thumbnail generation
- **Objective:** generate required assets using canonical SimLingo preprocessing.
- **Prerequisites:** Phase 1 manifest; source images/archives.
- **Steps:** implement `frame_extraction.py` (port), `simlingo_preprocess.py`, `build_images.py`; generate original 1024x512, 2x448x448 tiles, 320px thumbnails; emit image manifest.
- **Deliverables:** image assets + `demo/data/image_manifest.json`.
- **Tests:** dimensions (1024x512 original, 448x448 tiles, 320px thumbnail width); tile count==2; equivalence against canonical `dynamic_preprocess`/`build_transform`; idempotent rerun; no archive mutation.
- **DoD:** assets regenerated from manifest; equivalence test passes.
- **Blocks:** Phase 4.

### Phase 3 - M2 overlay export
- **Objective:** export real overlays from actual M2 runtime selection records.
- **Prerequisites:** Phase 1 manifest (fixture for dev, real for acceptance); actual M2 selection records available for real overlays.
- **Steps:** define record adapter; load actual records; map to selection geometry; render SVGs; emit overlay manifest/provenance.
- **Deliverables:** `scripts/export_m2_selection_overlays.py` (Issue-specified CLI, compatible wrapper) + optional internal `demo/assets/overlay_export.py`; SVGs under `demo/data/static/overlays/`; `demo/data/overlay_manifest.json`.
- **Tests:** overlay geometry matches record; rho/sample/tile coverage present; provenance fields present; fails on missing records (no fabrication).
- **DoD:** overlays generated only from real records; no real-overlay acceptance claim without actual records.
- **Can run independently of Phase 2** after Phase 1A/1B manifest exists (except final UI/static-path checks).

### Phase 4 — DB schema adapter + idempotent import
- **Objective:** import all demo data with provenance and pending-metric handling.
- **Prerequisites:** Phases 1-3 manifests/assets; metrics/profile sources; schema contract.
- **Steps:** implement `schema_local.sql`, `schema_adapter.py`, `import_data.py`; map manifests; upsert; mark missing metrics pending; produce import report.
- **Deliverables:** `demo/assets/import_data.py`, local DB, import report.
- **Tests:** schema compatibility; idempotent double import (row counts unchanged); provenance present; missing metrics marked `pending`; foreign keys/uniqueness.
- **DoD:** one-command import works and is repeatable.

### Phase 5 — Docs, rebuild workflow, acceptance verification
- **Objective:** reproducible operator workflow.
- **Prerequisites:** Phases 1-4.
- **Steps:** write `demo/assets/README.md`; document exact commands/env/prereqs; run full rebuild; complete acceptance checklist.
- **Deliverables:** README + verified command sequence.
- **Tests:** smoke end-to-end rebuild in clean temp output dir.
- **DoD:** acceptance checklist fully PASS or remaining blockers explicitly documented.

---

## 6. Data and provenance

### 6.1 Manifest/provenance fields (minimum)

**Frame manifest (`selected_frames.json`):**
- `frame_id` (stable, e.g. `{source_dataset}/{scenario}/{route}/{frame:04d}`)
- `source_dataset`, `source_csv`, `source_row_index`/`row_key`
- `scenario`, `route`, `frame`, `command`, `speed_mps`, `is_stopped`
- `decision_lon`, `decision_lat`, `hazard_tags`
- `rgb_member_path`, `measurements_member_path`, `commentary_member_path`
- `selection_reason`, `seed`, `selected_at_utc`, `source_git_commit`

**Image manifest:**
- `frame_id`, `original_path`, `original_sha256`, `original_width`, `original_height`
- `tile_paths[]`, `tile_width`, `tile_height`, `tile_count`
- `thumbnail_path`, `thumbnail_width`
- `preprocess_source` (`third_party/simlingo/simlingo_training/utils/internvl2_utils.py`), `preprocess_call_params` (`input_size`, `max_num`, `use_global_img`, `transform`)
- `source_git_commit`, `generated_at_utc`

**Overlay manifest:**
- `overlay_id`, `frame_id`/`sample_id`, `rho`, `tile_index`
- `svg_path`, `source_record_path`, `source_record_key`
- `num_merges`, `num_splits`, `achieved_tokens`, `budget_feasible`
- `source_git_commit`, `generated_at_utc`

**Import report:**
- imported counts, skipped/upserted counts, pending-metrics count, source files, DB path, git commit, timestamps.

### 6.2 Rules
- Never fabricate metric values; missing => `status='pending'`, value `null`.
- Every generated artifact references source file(s) and git commit.
- IDs must be deterministic and stable across reruns.
- Keep source CSV row identity and archive member path for auditability.

---

## 7. Testing strategy

### 7.1 Unit tests
- `test_demo_frame_selection.py`
  - deterministic selection with seed 42.
  - exactly 40 frames.
  - required command/scenario coverage.
  - 3-4 stopped frames.
  - hazard examples present.
  - includes M6 junction/right-turn coverage.
  - no duplicates.
- `test_demo_simlingo_preprocess.py`
  - 1024x512 input => 2 tiles of 448x448 using canonical dynamic preprocess settings.
  - output matches canonical `dynamic_preprocess` geometry (and pixel/tensor equivalence where torch available).
  - thumbnail width 320.
  - fails on wrong source size unless override.
- `test_demo_overlay_export.py`
  - SVG rectangles/metadata match selection record geometry.
  - rho/sample/tile provenance present.
  - missing records raises (no fabricated overlay).

### 7.2 Integration tests
- `test_demo_asset_manifest.py` — build_images on fixture frames produces manifest with valid paths/checksums.
- `test_demo_import_idempotent.py` — double import keeps row counts stable; upserts update same keys; missing metrics become `pending`.

### 7.3 Regression / reproducibility
- Golden manifest fixture for frame selection (small synthetic CSV fixture mirroring real schema).
- Golden preprocess fixture: known 1024x512 image -> expected tile boxes/count/sizes.
- Rebuild smoke: run pick/build/export/import in temp dir with fixtures/mocked records.

### 7.4 Safety tests / guards
- Extraction test confirms no writes into archive dir and no full-archive extraction (only requested members).
- Import test confirms no fabricated numeric values for missing metrics.

---

## 8. Risks and dependency management

| Risk | Impact | Mitigation | Type |
|---|---|---|---|
| `m2/demo-data` branch missing | wrong-branch implementation / dirty worktree contamination | create dedicated branch/worktree from agreed clean base before Phase 1 | **BLOCKER (process)** |
| Phase0/M6 CSVs and SimLingo archives missing in workspace | cannot select/extract real frames | locate/download/extract-from-known-archive path; keep pipeline runnable with explicit paths; fail loudly if absent | **BLOCKER (data)** |
| M2 runtime selection records / ZIP missing | cannot generate real overlays/metrics | implement exporter/importer interfaces now; block real overlay acceptance until records provided | **BLOCKER for real overlay/metrics** |
| Issue prose preprocessing (153px crop) conflicts with canonical code | wrong “exact” transform | make canonical code authoritative; add equivalence test; document discrepancy for signoff | **NEEDS CONFIRMATION** |
| Moamen DB schema unavailable | importer may not match backend | local SQLite canonical schema + adapter layer + field mapping config | **MANAGEABLE ASSUMPTION** |
| Frontend expects specific URL/field names | integration mismatch | emit stable manifest fields + adapter mapping; confirm with Nour | **NEEDS CONFIRMATION** |
| Torch/torchvision unavailable for preprocess wrapper | cannot call canonical function directly | use PIL-only equivalent of verified `dynamic_preprocess` logic with golden equivalence test against canonical function when available | **MANAGEABLE** |
| Dirty unrelated files in current worktree | accidental commit/pollution | do not work on current branch; use clean worktree/branch; never stage unrelated files | **MANAGEABLE** |
| Large binaries in repo | repo bloat | store generated assets under ignored output path or agreed demo asset location; commit only manifests if required | **NEEDS CONFIRMATION** |

---

## 9. Final acceptance checklist (Issue #21)

| # | Acceptance criterion | Verification method | Status target |
|---|---|---|---|
| 1 | 40 curated frames selected | manifest count + test | PASS |
| 2 | Seed 42 deterministic selection | rerun diff + test | PASS |
| 3 | Covers all required commands and scenarios | validation report/test | PASS |
| 4 | Includes 3–4 stopped frames | manifest/test | PASS |
| 5 | Includes hazard examples | manifest/test | PASS |
| 6 | Includes M6 junction frames for right-turn coverage (Phase0 has none) | manifest/test | PASS |
| 7 | Original camera image 1024x512 produced | image metadata/test | PASS |
| 8 | Bottom-153px/resize-to-896x448/two-448x448 tiles behavior matches actual SimLingo preprocessing (canonical code) | equivalence test against `internvl2_utils` | PASS (or flagged if prose conflicts) |
| 9 | Two 448x448 tiles generated per frame | file count/dimensions | PASS |
| 10 | 320px thumbnails generated | dimensions/test | PASS |
| 11 | M2 overlays exported from actual runtime selection records only | provenance + code path; no synthetic generator | PASS |
| 12 | Requested rho/sample/tile overlay coverage present | overlay manifest | PASS |
| 13 | Overlay source provenance recorded | manifest/DB fields | PASS |
| 14 | Demo DB/import uses agreed backend schema (or adapter mapping) | schema adapter test | PASS/NEEDS CONFIRMATION |
| 15 | Frame metadata and image URLs imported | DB rows/query | PASS |
| 16 | Overlay metadata imported | DB rows/query | PASS |
| 17 | Experiment metrics imported | DB rows/query | PASS |
| 18 | Grid summaries imported | DB rows/query | PASS |
| 19 | M6 profiling data imported | DB rows/query | PASS |
| 20 | Imports are idempotent | double-run test | PASS |
| 21 | Source files and git commit recorded | DB/manifests | PASS |
| 22 | Missing metrics represented as `pending`, not fabricated | DB/test | PASS |
| 23 | Rebuild workflow documented and reproducible | README/this plan | PASS |
| 24 | Rebuild command sequence works in dependency order | smoke run | PASS |

---

## 10. Exact implementation commands (expected)

> **Not executed now.** Commands become runnable after Phase 0-4 implementation and input availability.

### Prerequisites
- Python env with project deps + PIL/numpy (and torch/torchvision if using canonical transform directly).
- Inputs available:
  - `data/simlingo_index/phase0_sample_1000.csv`
  - `data/index/m6/m6_junction_500.csv`
  - SimLingo archives or extracted frames root
  - M2 runtime selection records / comparison JSON (for real overlays)
  - `results/experiment_log.csv` and `docs/m6/phase0_10000_profiling.md` (or confirmed equivalents)

### Build/rebuild (canonical)
```bash
# 1) Curated frame selection (seed 42)
python demo/assets/pick_frames.py \
  --phase0-csv data/simlingo_index/phase0_sample_1000.csv \
  --m6-csv data/index/m6/m6_junction_500.csv \
  --out demo/data/selected_frames.json \
  --seed 42 --count 40

# 2) Build original + tiles + thumbnails (canonical SimLingo preprocessing)
python demo/assets/build_images.py \
  --manifest demo/data/selected_frames.json \
  --archives <SIMLINGO_ARCHIVES_DIR_OR_EXTRACTED_ROOT> \
  --out-dir demo/data/static \
  --thumbnail-width 320

# 3) Export M2 overlays from ACTUAL runtime selection records (required; no fabrication)
python scripts/export_m2_selection_overlays.py \
  --manifest demo/data/selected_frames.json \
  --selection-records <ACTUAL_M2_SELECTION_RECORDS_PATH> \
  --out-dir demo/assets/overlays

# 4) Idempotent DB import
python demo/assets/import_data.py \
  --frame-manifest demo/data/selected_frames.json \
  --image-manifest demo/data/image_manifest.json \
  --overlay-manifest demo/data/overlay_manifest.json \
  --metrics results/experiment_log.csv \
  --m6-profiling docs/m6/phase0_10000_profiling.md \
  --db demo/data/demo.sqlite
```

### Issue-stated shorthand (supported by wrappers)
```bash
python demo/assets/pick_frames.py && python demo/assets/build_images.py && python demo/assets/import_data.py
```
**ASSUMPTION:** in shorthand mode, `build_images.py`/`import_data.py` will invoke overlay export only when `--selection-records` is configured; otherwise import marks overlay/metrics as pending/missing_source and fails if `--require-overlays` is set. The explicit 4-step command is the authoritative reproducible workflow.

### Validation commands
```bash
python -m pytest -q tests/test_demo_frame_selection.py tests/test_demo_simlingo_preprocess.py tests/test_demo_overlay_export.py tests/test_demo_import_idempotent.py
```

---

## 11. Implementation notes / decisions (execution-first)

- **Decision (VERIFIED):** reuse `internvl2_utils.preprocess_image_batch/dynamic_preprocess/build_transform` as canonical tile transform.
- **Decision (VERIFIED):** reuse `drivesplit/vision/selection.py` geometry for overlay rendering.
- **Decision (VERIFIED by absence):** create `export_overlays.py` (missing) rather than searching further.
- **Decision (ASSUMPTION):** keep manifests JSON in `demo/data/` for human review; DB is derived artifact.
- **Decision (ASSUMPTION):** use local SQLite for development; adapter for Moamen schema.
- **Decision (ASSUMPTION):** thumbnail generated from original 1024x512 with width 320 and preserved aspect (no crop) unless Nour specifies otherwise.
- **Decision (ASSUMPTION):** stopped frames defined by speed threshold (e.g. < 0.1 m/s) sourced from CSV/measurement; final threshold confirmed during Phase 1.
- **NEEDS CONFIRMATION:** exact hazard taxonomy and “required commands/scenarios” list from Moamen/Nour/issue owner; Phase 1 will encode explicit config and validation report.

---

## 12. Genuine blockers / questions (only if needed)

No question blocks starting Phase 0/1 code scaffolding, but **real data/contract blockers block acceptance-complete execution**:

1. **Data blocker:** provide accessible paths for Phase0 CSV, M6 CSV, SimLingo archives/extracted frames, and actual M2 selection records (ZIP/json). Current workspace lacks them.
2. **Contract blocker (acceptance):** confirm canonical preprocessing acceptance when issue prose (“bottom 153 px crop”) differs from verified SimLingo code path. Recommended default: accept canonical code result and update issue text if needed.
3. **Schema blocker (integration):** provide Moamen’s demo DB schema / API contract, or approve local SQLite adapter-first delivery.

**Recommended first implementation step (can start now once branch is created):** Phase 1A scaffolding - implement `demo/assets/common.py`, `demo/assets/selection_rules.py`, and `demo/assets/pick_frames.py` with synthetic fixture CSVs/tests and a config-driven coverage report. This does **not** require the real Phase0/M6 CSVs and does **not** claim real-data acceptance; it unblocks manifest contract reviews with Moamen/Nour. Phase 1B real selection/acceptance starts when actual CSVs are available.
