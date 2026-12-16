# DriveSPLIT × SimLingo Implementation Report

## Status (living report)
- Current phase: **Phase 0 — Baseline and Safety Audit (completed, READ-ONLY)**
- Overall status: **BLOCKED FOR RUNTIME VALIDATION / READY TO BEGIN PHASE 1 CODE CHANGES ONLY AFTER APPROVAL-IMPLICIT PLAN GATES**

## Phase 0 — Baseline and Safety Audit

### 0.1 Repository identity and Git safety baseline (recorded before any edits)

#### Main DriveSPLIT repository
- Path: `C:\Users\mona mohamed\Downloads\paper\Carla-Draft`
- Branch: `m2-patchifier`
- HEAD: `8c2ba5f7ba9ab039169350c468be702ba81805e0`
- Remote: `origin https://github.com/Ahmed-fall/Carla-Draft.git (fetch/push)`
- Git status (start of Phase 0):
  - `## m2-patchifier...origin/m2-patchifier`
  - ` M tests/test_m2_sparse_encoder.py` (pre-existing user modification; PROTECTED)
  - `?? notebook078271d109.ipynb` (pre-existing untracked user file; PROTECTED)
  - `?? tests/test_m2_rgb_only_forward_feasibility.py` (pre-existing untracked user file; PROTECTED)

#### Nested SimLingo repository
- Path: `C:\Users\mona mohamed\Downloads\paper\Carla-Draft\third_party\simlingo`
- Branch: `main`
- HEAD: `743b243afd6cf5ff51b9fa1f8cac86f22d569684`
- Remote: `origin https://github.com/RenzKa/simlingo.git (fetch/push)`
- Git status (start of Phase 0):
  - `## main...origin/main` (clean)

### 0.2 Safety constraints applied
- No `git reset/clean/stash/checkout/switch/commit/push`.
- No remotes changed. No nested repo revision updated. No Git metadata reinitialized.
- No packages installed. No checkpoints downloaded. No environment modifications.
- No existing user-owned files modified.
- Phase 0 performed as audit only (no integration code/config changes).

### 0.3 Existing modifications / protected files
- PROTECTED (DriveSPLIT): `tests/test_m2_sparse_encoder.py` (modified).
- PROTECTED (DriveSPLIT): `notebook078271d109.ipynb` (untracked).
- PROTECTED (DriveSPLIT): `tests/test_m2_rgb_only_forward_feasibility.py` (untracked).
- PROTECTED (SimLingo): all tracked files; repo clean.

### 0.4 SimLingo visual/runtime call chain (inspected)

#### Model construction
- `simlingo_training/models/driving.py:62-69` (`DrivingModel.__init__`): instantiates `self.vision_model` via Hydra (`VLMEncoderModel`); also instantiates language model and adaptors.
- `simlingo_training/models/encoder/vlm.py:22-45` (`VLMEncoderModel.__init__`): creates `LingoInternVLModel(self.variant, *cfg)` for `internvl2`; sets `image_encoder.processor/use_global_img`; nulls language model refs (`image_encoder.language_model=None`, `image_encoder.model.language_model=None`); freezes params then unfreezes `self.image_encoder.model.mlp1`.
- `simlingo_training/models/encoder/internvl2_model.py:7-16` (`LingoInternVLModel.__init__`): loads full InternVL2 with `AutoModel.from_pretrained(variant, trust_remote_code=True)`.

#### Training/preprocessing path
- `simlingo_training/dataloader/datamodule.py:50-61`: fixed `NUM_IMAGE_PATCHES=2`, computes fixed `num_image_tokens_total`.
- `datamodule.py:233-270`: collate builds image batch `[BS,T,NP,C,H,W]` (assert `T==1`), uses `preprocess_image_batch(..., max_num_grid=grid_nums[idx])`, stacks tiles with `torch.stack`.
- `datamodule.py:272-305`: builds conversation/question templates with fixed `self.num_image_tokens_total`; creates `LanguageLabel` prompt objects.
- `simlingo_training/utils/internvl2_utils.py:179-271`: `preprocess_image_batch()` uses `dynamic_preprocess()` (aspect-ratio dependent) + `build_transform()`.

#### Inference path
- `team_code/agent_simlingo.py:377-405`: crops image, builds transform, runs `dynamic_preprocess(..., use_thumbnail=cfg.model.vision_model.use_global_img, max_num=2)`, stacks to `[1,T,NP,C,H,W]`.
- `agent_simlingo.py:607-667`: builds prompt and hardcodes `num_patches_all = 2`, inserts `IMG_CONTEXT * self.num_image_token * num_patches_all`, tokenizes prompt, packages `DrivingInput`.

#### Visual feature extraction + insertion (shared critical path)
- `simlingo_training/models/driving.py:120-126` (inference forward) and `200-206` (forward_model/training): calls `self.vision_model.image_encoder.replace_placeholder_tokens(...)` with `pixel_values=driving_input.camera_images` and prompt placeholder IDs.
- `internvl2_model.py:23-153` (`replace_placeholder_tokens`):
  - Extracts `inputs_embeds` and `input_ids`.
  - Replaces special waypoint/target tokens using placeholder coords.
  - For images: asserts `T==1`, reshapes to `[BS*NP,C,H,W]`, calls `self.model.extract_feature(pixel_values_tmp)`, flattens to `[BS*NP*256, C_embed]`.
  - Flattens input embeds/ids globally (`BS*N_embed`), selects `input_ids == IMG_CONTEXT_TOKEN_ID`, assigns `vit_embeds` directly.
  - **Fallback on exception truncates** to `n_token` (`vit_embeds[:n_token]`) and prints warning (unsafe cross-batch/global behavior).

### 0.5 Vanilla visual feature shape/dimension (code evidence)
- Collate/inference produce image tiles as `[BS,T,NP,C,H,W]`, `T==1`, tile size 448x448, C=3 (`datamodule.py:241-270`, `agent_simlingo.py:399-405`).
- Encoder reshapes to `[BS*NP,3,448,448]` and calls InternVL2 `extract_feature()` (`internvl2_model.py:110-126`).
- Replacement uses LLM embedding hidden dim (`C_embed = inputs_embeds.shape[-1]`, expected 896 for InternVL2-1B path) and inserts flattened visual tokens into IMG_CONTEXT positions (`internvl2_model.py:107-147`).
- Dense reference contract in M2 confirms InternVL2-1B dense path: tile -> 256 visual tokens/projected to 896 (`drivesplit/vision/dense_internvit_reference.py:43-92`).

### 0.6 M2 architecture (inspected)
- M2 patchifier: `drivesplit/vision/multiscale_patchifier.py` (MultiScaleSplitVision, selection+optional pretrained sparse encoder path).
- Multiscale embeddings (original InternViT embedding reuse): `drivesplit/vision/multiscale_embeddings.py`.
- Sparse encoder (per-sample correctness-first, no varlen FA integration): `drivesplit/vision/sparse_encoder.py`.
- SimLingo 6D adapter: `drivesplit/vision/simlingo_input_adapter.py` (`[BS,T,NP,C,H,W] -> [BS*T*NP,C,H,W]` with metadata/restore).
- Projection adapters: `drivesplit/vision/sparse_projection_adapter.py` (experimental sparse 1024->896; Patch28->4096 learned bridge, not original mlp1 equivalence).
- Dense reference: `drivesplit/vision/dense_internvit_reference.py`.

### 0.7 Known baseline limitations/blockers (evidence)

1. **Unsafe placeholder insertion (Critical, VERIFIED).** `internvl2_model.py:127-147` globally flattens and truncates on mismatch.
2. **Fixed tile/prompt contract (High, VERIFIED).** `datamodule.py:50-61,233-255,272-273` and `agent_simlingo.py:394,636-641` hardcode/assume 2 patches.
3. **Variable NP batching fragility (High, VERIFIED).** `internvl2_utils.py:231-271` can vary NP by aspect ratio; collate stacks patches with `torch.stack` (`datamodule.py:196-205`).
4. **M2 output contract mismatch for LLM insertion (Critical, VERIFIED in code).** `multiscale_patchifier.py:749-760,856-872` sets `tokens = encoder_info["hidden_states"]` (1024-d) while projected tokens are stored only in aux.
5. **M2 not wired to SimLingo 6D runtime (High, VERIFIED).** No `simlingo_input_adapter` usage in `multiscale_patchifier.py`; SimLingo has no M2 mode.
6. **Potential M2 import mismatch in committed state (High, VERIFIED locally).** `multiscale_patchifier.py:31-35` imports `select_multiscale_quadtree_budgeted_faithful`, but `selection.py` defines `select_multiscale_quadtree(...)`, `select_multiscale_quadtree_sequential(...)`, and `select_multiscale_quadtree_faithful_budgeted(...)` (no `select_multiscale_quadtree_budgeted_faithful` symbol). This currently breaks import/collection through `drivesplit.vision.__init__`.
7. **Windows test collection blocker (Medium, VERIFIED).** `drivesplit/utils/experiment_logger.py` imports `fcntl` (POSIX-only), causing pytest collection error on Windows for `tests/test_route_splits_and_metrics.py`.
8. **Runtime validation blocked by missing ML deps (BLOCKED).** Python 3.11.9 present; `torch`/`transformers` not installed in this environment (`ModuleNotFoundError: No module named 'torch'`). Pytest 7.4.3 installed.
9. **FlashAttention varlen not proven (NOT VERIFIED/BLOCKED).** Sparse encoder is per-sample loop (`sparse_encoder.py:17-25,202-239`); no local InternViT attention source inspected from HF remote code.

### 0.8 Baseline test/runtime evidence (Phase 0)

#### Environment
- Command: `python --version`
  - Output: `Python 3.11.9`
- Command: `python -c "import torch, transformers; print(torch.__version__); print(transformers.__version__)"`
  - Result: FAIL (missing deps)
  - Output: `ModuleNotFoundError: No module named 'torch'`
- Command: `python -m pytest --version`
  - Output: `pytest 7.4.3`

#### Test collection attempt
- Command: `python -m pytest --collect-only -q`
- Result: **2 collection errors, 6 tests collected before interruption** (not a passing baseline)
- Evidence (summary):
  - `ERROR tests/test_route_splits_and_metrics.py` due to `ModuleNotFoundError: No module named 'fcntl'` from `drivesplit/utils/experiment_logger.py:10`
  - `ERROR tests/test_shared_components.py` due to `ImportError: cannot import name 'select_multiscale_quadtree_budgeted_faithful' from 'drivesplit.vision.selection'` (triggered via `drivesplit/vision/__init__.py` -> `multiscale_patchifier.py:25-35`)

### 0.9 Phase 0 gate evaluation

Acceptance criteria:
- Both repository identities and Git states documented: **PASS**
- Existing modifications identified and protected: **PASS**
- SimLingo call chain documented: **PASS**
- Vanilla visual feature shape and dimension documented: **PASS (code-evidence; runtime tensor capture blocked by missing torch/model deps)**
- Known M2 limitations documented: **PASS**
- No existing user changes modified: **PASS**

**Phase 0 result: PASS (audit complete).**

### 0.10 Stop-condition / blocker notes before Phase 1
- Phase 1 requires code edits in SimLingo files (allowed by plan, but must be scoped and careful) and tests.
- Runtime/integration proof requiring torch/transformers/InternVL2 checkpoint is currently **BLOCKED** in this environment.
- There is a pre-existing import mismatch (`select_multiscale_quadtree_budgeted_faithful` vs `select_multiscale_quadtree_faithful_budgeted`) that can block unrelated M2 test collection; Phase 1 must not silently repurpose this into an unrelated refactor. Any fix outside Phase 1 scope requires explicit justification.
- The `fcntl` Windows issue affects unrelated test collection; avoid touching unrelated files.

## Phase 1 — Per-sample tile and IMG_CONTEXT contract (NOT STARTED)

Planned scope (only):
- `third_party/simlingo/simlingo_training/models/encoder/internvl2_model.py`
- `third_party/simlingo/simlingo_training/dataloader/datamodule.py`
- `third_party/simlingo/team_code/agent_simlingo.py`
- `third_party/simlingo/simlingo_training/utils/internvl2_utils.py` (only if necessary)
- Isolated tests for this contract

Pre-implementation notes:
- Must remove truncation fallback and global cross-sample flatten assignment.
- Must add per-sample feature/placeholder count validation with descriptive errors including sample index and both counts.
- Must preserve T==1 and valid fixed-NP Vanilla behavior.
- Must not start M2 Dense-14/Adaptive integration.

## Phase 2-7
Not started.

## Phase 1 — Per-sample tile and IMG_CONTEXT contract (IMPLEMENTED, static/logical validation complete; runtime pending Kaggle)

### Scope (only)
- `third_party/simlingo/simlingo_training/models/encoder/internvl2_model.py`
- `third_party/simlingo/simlingo_training/dataloader/datamodule.py`
- `third_party/simlingo/simlingo_training/utils/internvl2_utils.py`
- `third_party/simlingo/team_code/agent_simlingo.py`
- Isolated test: `tests/test_phase1_tile_placeholder_contract.py`

No M2 integration started. No unrelated files modified.

### Root cause (confirmed)
- `replace_placeholder_tokens()` flattened `inputs_embeds`/`input_ids` across the whole batch (`BS*N_embed`) and assigned flattened visual tokens globally (`selected = input_ids == IMG_CONTEXT`). On mismatch it caught exceptions and truncated (`vit_embeds[:n_token]`), causing silent corruption/cross-sample risk.
- Dataloader fixed prompt image token budget to `NUM_IMAGE_PATCHES=2` and did not validate actual per-sample tile counts from dynamic preprocessing.
- Agent hardcoded `num_patches_all = 2` for prompt IMG_CONTEXT expansion.
- `preprocess_image_batch()` stacked per-sample tiles with no explicit incompatible-NP diagnostic.

### Implementation (what changed)

#### `internvl2_model.py` (`replace_placeholder_tokens`)
- Preserves `T==1` assertion for 6D input.
- Accepts 6D `[BS,T,NP,C,H,W]` and legacy 5D `[BS,NP,C,H,W]`; 4D is allowed only when total tiles are divisible by batch size (explicit error otherwise).
- Extracts features per flattened tile batch, normalizes to `[BS,NP,n_tok,C_embed]`, then builds per-sample visual token tensors.
- Validates feature batch dim and hidden dim (`C_embed`) explicitly.
- Performs **per-sample** placeholder assignment only (`input_ids[b] == IMG_CONTEXT_TOKEN_ID`).
- On count mismatch raises `ValueError` including sample index, `placeholders`, `visual_tokens`, `tiles_per_sample`, and `seq_len`.
- **Removed truncation fallback and global cross-sample flattening assignment.**

#### `datamodule.py` (`dl_collate_fn`)
- Tracks actual per-sample NP from preprocessed image tensor.
- Validates raw image shape consistency per sample.
- Derives `num_image_tokens_total` from actual NP (`self.num_image_tokens_per_patch * actual_num_patches_per_sample[0]`) when building prompt templates.
- Keeps fixed-batch stacking behavior but makes NP contract explicit; incompatible per-sample counts are rejected clearly.

#### `utils/internvl2_utils.py` (`preprocess_image_batch`)
- Records `num_patches_per_sample` per image.
- Raises explicit `ValueError` when batch has inconsistent tile counts (includes counts/unique values).
- Returns `num_patches_per_sample` metadata in output dict (additive, backward-compatible).

#### `agent_simlingo.py` (inference prompt construction)
- Replaces hardcoded `num_patches_all = 2` with actual `int(processed_image.shape[1])` for IMG_CONTEXT expansion.

### Tests written (not runtime-executed locally due missing torch)
File: `tests/test_phase1_tile_placeholder_contract.py` (uses `pytest.importorskip("torch")`)
Covers:
- Correct per-sample assignment for 2 samples, no cross-sample leakage.
- Mismatch raises `ValueError` containing sample index and both counts.
- No truncation fallback: original embeddings unchanged on mismatch.
- 5D fixed-NP vanilla-compatible input accepted.
- Ambiguous 4D input rejected when not divisible by batch.

### Validation performed
- STATICALLY VERIFIED: code inspection of all modified call paths and shape contracts.
- STATICALLY VERIFIED: `python -m py_compile` passed for:
  - `third_party/simlingo/simlingo_training/models/encoder/internvl2_model.py`
  - `third_party/simlingo/simlingo_training/dataloader/datamodule.py`
  - `third_party/simlingo/simlingo_training/utils/internvl2_utils.py`
  - `third_party/simlingo/team_code/agent_simlingo.py`
  - `tests/test_phase1_tile_placeholder_contract.py`
- UNIT TEST WRITTEN, NOT EXECUTED (torch missing locally): `tests/test_phase1_tile_placeholder_contract.py` collected as skipped in this environment.
- RUNTIME NOT VERIFIED / KAGGLE TEST REQUIRED: real SimLingo collate, inference prompt construction, and InternVL2 `extract_feature` execution.

### Regression/risk review
- Vanilla fixed-NP path preserved (same T==1 assumption; 5D/6D supported; equal NP still required).
- No truncation/padding/cross-sample reassignment remains in the modified image-placeholder path.
- Waypoint placeholder replacement logic left intact.
- Potential behavior change (intentional): mismatched placeholder/feature counts now raise instead of silently truncating.
- Potential behavior change (intentional): inconsistent NP in a batch now raises a clear error in preprocessing (previously would fail at stack with less explicit message).
- Agent/inference prompt now follows actual tile count; if actual NP differs from 2, prompt now matches features (safer than before).

### Phase 1 gate evaluation
- Per-sample placeholder insertion: **IMPLEMENTED / STATICALLY VERIFIED** (runtime pending)
- Exact feature/placeholder count validation: **IMPLEMENTED / STATICALLY VERIFIED** (runtime pending)
- No silent truncation: **IMPLEMENTED / STATICALLY VERIFIED**
- Consistent tile count handling: **IMPLEMENTED (explicit checks) / STATICALLY VERIFIED** (runtime pending)
- Preserve valid Vanilla behavior: **LOGICALLY REVIEWED / STATICALLY VERIFIED** (runtime pending)
- Explicit rejection of unsupported batching cases: **IMPLEMENTED / STATICALLY VERIFIED**

**Phase 1 implementation gate: PASS (static/logical). Runtime validation: PENDING KAGGLE.**

### Git status after Phase 1 (for traceability)
- DriveSPLIT: pre-existing `M tests/test_m2_sparse_encoder.py`, `?? notebook078271d109.ipynb`, `?? tests/test_m2_rgb_only_forward_feasibility.py` unchanged; added `?? DRIVESPLIT_SIMLINGO_IMPLEMENTATION_REPORT.md`, `?? tests/test_phase1_tile_placeholder_contract.py`.
- SimLingo: modified only `simlingo_training/dataloader/datamodule.py`, `simlingo_training/models/encoder/internvl2_model.py`, `simlingo_training/utils/internvl2_utils.py`, `team_code/agent_simlingo.py`.

## Phase 2 — M2 Dense-14 integration (PARTIALLY IMPLEMENTED, static/logical validation complete; runtime pending Kaggle)

### Scope implemented
- `third_party/simlingo/simlingo_training/models/encoder/vlm.py` (config plumbing)
- `third_party/simlingo/simlingo_training/models/encoder/internvl2_model.py` (mode + Dense-14 path)
- `drivesplit/vision/multiscale_patchifier.py` (minimal prerequisite import fix + Phase 4 contract flag)
- Test: `tests/test_phase2_dense14_m2_integration.py`

### Prerequisite consistency fix (documented)
- Fixed pre-existing M2 import/name mismatch: `multiscale_patchifier.py` imported/called `select_multiscale_quadtree_budgeted_faithful` but `selection.py` defines `select_multiscale_quadtree_faithful_budgeted`. Updated import/call to the existing function name. This was required for M2 module importability; no selection semantics changed.

### Implementation
- VLM passes `vision_tokenizer_mode` (default `vanilla`) to image encoder.
- `LingoInternVLModel` now supports explicit modes: `vanilla` (default) and `dense14_m2`.
- Vanilla path unchanged: uses original `self.model.extract_feature(pixel_values_flat)`.
- Dense-14 M2 path reuses already-loaded original modules only (no second checkpoint, no extra module registration):
  - `self.model.vision_model.embeddings(pixel_values_flat)` (original patch/CLS/pos embeddings)
  - `self.model.vision_model(... pixel_embeds=embeddings ...)` (original InternViT encoder)
  - CLS removal
  - original pixel shuffle (`self.model.pixel_shuffle`, fallback mirrors InternVL2 v2 only for 0.5)
  - original `self.model.mlp1(...)` projection to LLM dim (896)
- Dense-14 mode validates 6D SimLingo input via `drivesplit.vision.simlingo_input_adapter.adapt_simlingo_6d_to_tile_batch(...)` (T==1), then flattens tiles in preserved BS/T/NP order.
- Per-sample placeholder assignment/validation from Phase 1 remains active.

### Validation performed
- STATICALLY VERIFIED: code path traces for vanilla vs dense14_m2.
- STATICALLY VERIFIED: py_compile passed for modified files and new test.
- UNIT TEST WRITTEN, NOT EXECUTED locally (torch missing): `tests/test_phase2_dense14_m2_integration.py` covers mode default/rejection, vanilla uses extract_feature, dense14 uses original module path and not extract_feature, per-sample insertion.
- RUNTIME NOT VERIFIED / KAGGLE TEST REQUIRED: numerical equivalence Dense-14 vs Vanilla on real InternVL2-1B, hidden-state equivalence, end-to-end SimLingo forward.

### Phase 2 gate status
- Reuse existing InternVL2 modules / no second checkpoint: **IMPLEMENTED / STATICALLY VERIFIED**
- Dense-14 explicitly selectable, Vanilla default: **IMPLEMENTED**
- 6D adapter connected for Dense-14: **IMPLEMENTED / STATICALLY VERIFIED**
- Numerical equivalence to Vanilla: **PENDING KAGGLE RUNTIME**
- End-to-end SimLingo integration proof: **PENDING KAGGLE RUNTIME**

**Phase 2 implementation gate: PARTIAL PASS (static). Runtime equivalence pending Kaggle.**

## Phase 4 — Projection/output contract (MINIMAL SAFE FIX STARTED)
- Added `return_projected_tokens` config flag to `MultiScaleSplitVision` (default `False`, preserves existing behavior).
- When `use_pretrained_sparse_encoder=True` and `return_projected_tokens=True`, `VisionOutput.tokens` returns projected 896-d tokens; hidden states preserved in `aux_timing['hidden_states']`.
- If projected tokens are requested but unavailable, raises explicit RuntimeError (no silent fallback).
- STATICALLY VERIFIED by code inspection/py_compile only; runtime pending Kaggle.

## Phases 3,5,6,7 — NOT IMPLEMENTED / PENDING
- Phase 3 (adaptive multiscale integration into SimLingo): not implemented. Requires variable-token prompt/placeholder contract redesign (Phase 1 fixed-count assumption remains for prompts except actual-NP derivation) and careful projection support constraints (56 unsupported in mixed patch28 adapter path).
- Phase 5 (true FlashAttention varlen): not implemented. Local InternViT attention source unavailable; do not claim integration.
- Phase 6 (full integration/evaluation test preparation): partially prepared (Phase 1/2 tests authored); full Kaggle suite still needed.
- Phase 7 (final static/scientific audit): not completed.

## Kaggle handoff (minimum runnable tests)

### Environment prerequisites (Kaggle)
- Python with torch/transformers installed (Kaggle default usually has torch). `transformers`/`timm`/project deps as needed.
- For real model equivalence: InternVL2-1B checkpoint available locally or via HF cache.
- For SimLingo end-to-end: SimLingo deps + dataset/checkpoint.

### Commands
1. Collect/skip-safe Phase 1 tests:
   - `pytest -q tests/test_phase1_tile_placeholder_contract.py`
2. Collect/skip-safe Phase 2 tests:
   - `pytest -q tests/test_phase2_dense14_m2_integration.py`
3. Existing M2 tests (after dependency install / excluding known Windows-only unrelated failures):
   - `pytest -q tests/test_m2_simlingo_input_adapter.py`
   - `pytest -q tests/test_m2_dense_reference.py` (needs torch/model weights availability)

### Manual Kaggle runtime checks required (not executed here)
- Dense-14 vs Vanilla equivalence on real InternVL2-1B:
  - Load model once.
  - Build same 6D pixel_values `[BS,T,NP,3,448,448]`.
  - Run vanilla `extract_feature` path and dense14_m2 path.
  - Assert `max_abs_diff` is 0.0 or within documented bf16/fp16 tolerance.
- Placeholder insertion end-to-end:
  - Construct real prompt IDs with IMG_CONTEXT tokens matching NP*256.
  - Run `replace_placeholder_tokens` in vanilla and dense14_m2.
  - Assert inserted embeddings identical (or tolerance) and no mismatch errors.
- Mismatch case:
  - Intentionally set placeholder count wrong; confirm ValueError includes sample index and both counts.

### Expected PASS/FAIL
- PASS: all Phase 1/2 tests pass; mismatch raises with sample index/counts; no truncation; Dense-14 equals Vanilla within tolerance.
- FAIL: any cross-sample leakage, silent truncation, missing mismatch error, or Dense-14 numerical mismatch beyond tolerance.

## Final status (honest)
- Implementation complete: **NO** (Phases 1-2 partial, Phase 4 minimal fix only)
- Static and logical validation complete: **PARTIAL** (for changed scope only)
- Tests written but not executed: **YES** (Phase 1/2; local torch unavailable)
- Runtime tests pending Kaggle: **YES**
- Performance results pending: **YES**
- Driving evaluation results pending: **YES**
- Unsupported configurations: adaptive mixed-scale 56 projection; true varlen FlashAttention; variable-NP batch collation beyond equal-NP rejection.
- Known limitations: pre-existing M2 selection-name mismatch fixed minimally; fcntl Windows issue untouched; no end-to-end SimLingo runtime proof in this session.

## Phase 3 — Adaptive multiscale M2 integration (PARTIALLY IMPLEMENTED / STATICALLY REVIEWED)

### Implemented
- `LingoInternVLModel` supports `vision_tokenizer_mode='adaptive_m2'` (aliases: `adaptive`, `m2_adaptive`).
- Adaptive config fields added (default-safe): `m2_rho` (default 1.0), `m2_selection_mode`, `m2_decision_head_arch`, `m2_return_projected_tokens`.
- Lazy M2 patchifier construction reuses already-loaded `self.model.vision_model` and `self.model.mlp1` (no second checkpoint). Uses `build_multiscale_embedder_from_vision_model` and `MultiScaleSplitVision` with pretrained sparse encoder enabled and projected-token output enabled.
- Adaptive feature extraction is correctness-first per-sample/per-tile loop (no cross-sample packing/attention). Produces per-sample projected 896-d token lists.
- Per-sample placeholder/feature count validation (Phase 1) applies to adaptive outputs; mismatch raises.

### Scientific/architectural notes
- Preserves M2 pre-ViT selection/encoding principle (patchifier runs before original InternViT encoder inside M2 sparse path).
- Preserves token ordering by iterating samples then tiles in order and concatenating tile tokens per sample.
- Does NOT claim 56-scale mixed projection support; existing M2 projection guards remain.
- Does NOT implement variable-token prompt regeneration inside SimLingo training dataloader/agent automatically.

### Limitations (explicit)
- End-to-end adaptive requires IMG_CONTEXT placeholder count to equal produced adaptive token count. Current SimLingo prompt builders (agent/datamodule) derive fixed counts from actual NP*256 (Vanilla/Dense-14 contract). Therefore adaptive_m2 is **runtime-pending** and may raise mismatch unless prompt counts are constructed to match selected tokens (or rho/config yields same count).
- No Kaggle runtime proof yet.

## Phase 4 — Projection and variable-length output contract (PARTIALLY IMPLEMENTED)

### Implemented
- M2 patchifier: `return_projected_tokens` config flag (default False) to expose 896-d projected tokens as `VisionOutput.tokens` when pretrained sparse encoder produces them; hidden states preserved in `aux_timing['hidden_states']`; explicit error if projected tokens requested but missing.
- Dense-14 SimLingo path returns projected 896-d tokens via original mlp1 path.
- Adaptive SimLingo path expects projected 896-d tokens and validates feature dim against LLM embedding dim.

### Not completed / pending
- Full variable-length prompt construction for adaptive mode in training dataloader/inference agent.
- Runtime validation for mixed-scale supported configs.

## Phase 5 — True FlashAttention varlen (NOT SUPPORTED LOCALLY / CORRECT FALLBACK KEPT)

### Audit result
- InternViT attention implementation is not present in local SimLingo source; SimLingo loads `AutoModel.from_pretrained(..., trust_remote_code=True)`.
- M2 sparse encoder uses per-sample correctness-first loop (`drivesplit/vision/sparse_encoder.py`), not packed FlashAttention varlen kernel integration.
- Packed `cu_seqlens` metadata exists in M2 but is not evidence of true FA varlen attention.

### Decision
- **True FlashAttention varlen: NOT IMPLEMENTED / NOT CLAIMED.**
- **Fallback retained:** per-sample execution path (correctness-first), which prevents cross-sample attention by construction.
- Kaggle/runtime source inspection required before any FA varlen claim.

## Phase 6 — Training/inference integration and full evaluation suite (PREPARED, NOT EXECUTED)

### Implemented/prepared
- Unit/contract tests authored: Phase 1/2/3.
- Consolidated Kaggle runner: `scripts/kaggle_drivesplit_simlingo_validation.py`.
- Manual Kaggle checks documented in this report.

### Required Kaggle runtime/evaluation matrix (PENDING USER EXECUTION)
- Vanilla forward (train/infer path), Dense-14 forward, Adaptive (supported configs).
- Batch sizes >1, fixed NP, mismatch NP cases.
- rho values (e.g. 1.0, 0.7) for supported adaptive configs.
- Placeholder/feature exact match; mismatch raises.
- No NaN/Inf.
- Dense-14 vs Vanilla max abs diff.
- Latency/FPS/GPU memory.
- Waypoint L2/ADE/FDE vs Vanilla on same benchmark.

## Phase 7 — Final static/scientific/architectural acceptance audit

### Static audit checks performed
- Py_compile PASS: modified SimLingo files, modified M2 patchifier, new tests, Kaggle script.
- Diff scope reviewed (`git status` in both repos).
- No forbidden git operations used.
- No package installs/checkpoint downloads.
- Vanilla default preserved (`vision_tokenizer_mode` default `vanilla`).
- No truncation fallback in modified placeholder path.
- Per-sample assignment present.
- Dense-14 path uses already-loaded model modules only.

### Findings remaining
- Adaptive prompt-count contract not fully integrated end-to-end (known, documented).
- No local runtime numerical equivalence proof.
- FA varlen unsupported/unproven.
- Pre-existing unrelated Windows `fcntl` collection issue untouched.

## Phase 8 — Consolidated Kaggle validation package

### Deliverables
- Report: `DRIVESPLIT_SIMLINGO_IMPLEMENTATION_REPORT.md`
- Tests: `tests/test_phase1_tile_placeholder_contract.py`, `tests/test_phase2_dense14_m2_integration.py`, `tests/test_phase3_adaptive_m2_contract.py`
- Runner: `scripts/kaggle_drivesplit_simlingo_validation.py`

### Kaggle commands
1. `python -m pytest -q tests/test_phase1_tile_placeholder_contract.py tests/test_phase2_dense14_m2_integration.py tests/test_phase3_adaptive_m2_contract.py`
2. `python scripts/kaggle_drivesplit_simlingo_validation.py --run-mocked --run-real-dense14 --model-id OpenGVLab/InternVL2-1B --device cuda --out /kaggle/working/drivesplit_simlingo_kaggle_validation_report.json`

### Expected results / interpretation
- PASS: mocked tests all pass; real dense14 max_abs_diff is 0.0 (fp32) or very small tolerance for bf16; shapes identical.
- FAIL: any mismatch exception missing, any leakage, any truncation, any shape mismatch, or dense14 diff beyond tolerance.

## Final phase-by-phase status
- Phase 0: PASS (audit)
- Phase 1: IMPLEMENTED / STATIC PASS / RUNTIME PENDING KAGGLE
- Phase 2: IMPLEMENTED PARTIAL / STATIC PASS / RUNTIME PENDING KAGGLE
- Phase 3: IMPLEMENTED PARTIAL / STATIC PASS / RUNTIME PENDING KAGGLE
- Phase 4: IMPLEMENTED PARTIAL / STATIC PASS / RUNTIME PENDING KAGGLE
- Phase 5: NOT SUPPORTED (correct fallback retained) / NOT CLAIMED
- Phase 6: TESTS/PACKAGE PREPARED / RUNTIME PENDING KAGGLE
- Phase 7: STATIC AUDIT COMPLETED WITH LIMITATIONS
- Phase 8: PACKAGE PREPARED

## Post-Phase 8 Update — Self-contained vendored SimLingo (migration)
- SimLingo source was vendored into the DriveSPLIT repo at `simlingo/` (tracked copy) so clean-clone Kaggle users do not need access to the original SimLingo repo.
- Original nested `third_party/simlingo/` repo and its git metadata were left untouched.
- Preserved licenses: `simlingo/LICENSE` (Apache-2.0) and `simlingo/LICENCE_Dataset`.
- The 5 integration-modified SimLingo files were copied from local SimLingo integration commit `842ebdab93f25296e9c5a8fedccc1b659bb6531c` and verified by hash match.
- Large binary/map/dataset artifacts (`.h5/.npy/.zip/.mp4` etc., 86 files) were excluded and documented in `DRIVESPLIT_SIMLINGO_VENDORED_MIGRATION_REPORT.md`.
- Tests/Kaggle script updated to prefer vendored `simlingo/` path (fallback to `third_party/simlingo/`).
- Runtime validation still pending Kaggle.
