# DriveSPLIT × SimLingo Read-Only Technical Review (Phases 0–8)

**Review type:** READ-ONLY (no project source files modified, no fixes applied, no dependency installs, no checkpoint downloads)  
**Reviewed path:** `C:\Users\mona mohamed\Downloads\paper\Carla-Draft`  
**Nested SimLingo:** `C:\Users\mona mohamed\Downloads\paper\Carla-Draft\third_party\simlingo`  
**Reviewed artifacts:** `DRIVESPLIT_SIMLINGO_IMPLEMENTATION_REPORT.md`, all current git diffs in both repos, new tests/scripts, relevant original source files.

## 1. Current State (recorded)

### DriveSPLIT repo
- Branch: `m2-patchifier`
- HEAD: `8c2ba5f7ba9ab039169350c468be702ba81805e0`
- `git status --short` (initial):
  - ` M drivesplit/vision/multiscale_patchifier.py`
  - ` M tests/test_m2_sparse_encoder.py` (pre-existing user change)
  - `?? DRIVESPLIT_SIMLINGO_IMPLEMENTATION_REPORT.md`
  - `?? notebook078271d109.ipynb` (pre-existing user untracked)
  - `?? scripts/kaggle_drivesplit_simlingo_validation.py`
  - `?? tests/test_m2_rgb_only_forward_feasibility.py` (pre-existing user untracked)
  - `?? tests/test_phase1_tile_placeholder_contract.py`
  - `?? tests/test_phase2_dense14_m2_integration.py`
  - `?? tests/test_phase3_adaptive_m2_contract.py`

### SimLingo nested repo
- Branch: `main`
- HEAD: `743b243afd6cf5ff51b9fa1f8cac86f22d569684`
- `git status --short` (initial):
  - ` M simlingo_training/dataloader/datamodule.py`
  - ` M simlingo_training/models/encoder/internvl2_model.py`
  - ` M simlingo_training/models/encoder/vlm.py`
  - ` M simlingo_training/utils/internvl2_utils.py`
  - ` M team_code/agent_simlingo.py`

## 2. Evidence Summary by Requested Area

### A. Adaptive M2 Integration
**Status: PARTIAL / BLOCKED for true end-to-end adaptive claims**

- **Pre-ViT selection exists in M2 patchifier (code):** `MultiScaleSplitVision.forward()` computes `merge_scores_56/split_scores_28`, calls `select_multiscale_quadtree*`, obtains selected `tokens/area_k/metadata`, then runs `_run_pretrained_sparse_encoder()` when `use_pretrained_sparse_encoder=True` (`drivesplit/vision/multiscale_patchifier.py:640-760`). This is pre-ViT token selection before InternViT encoder call.
- **14/28/56 representations exist:** patchifier builds `fine_tokens, coarse_tokens, super_tokens` and fine/coarse/super grid HW (`multiscale_patchifier.py:645-760`); selection module defines 56/28/14 quadtree selection (`drivesplit/vision/selection.py:23-120,79+`).
- **SPLIT decision head connected in M2 path:** faithful mode uses `SplitDecisionHeadSPLIT` and `split_probs_56/split_probs_28` (`multiscale_patchifier.py:681-719`); legacy mode uses `SplitDecisionHead` (`667-679`).
- **SimLingo adaptive wiring is partial:** `LingoInternVLModel._get_m2_patchifier()` builds M2 patchifier with `use_pretrained_sparse_encoder=True`, `return_projected_tokens=True`, original `vision_model/mlp1` (`internvl2_model.py:55-108`). `_extract_visual_features_adaptive_m2()` runs patchifier per sample/tile and returns per-sample projected token lists (`166-214`).
- **Critical end-to-end gap:** SimLingo prompt builders still create IMG_CONTEXT count from fixed NP*256 (`datamodule.py:301-303`, `agent_simlingo.py:634-641`). Encoder now enforces exact per-sample match and raises on mismatch (`internvl2_model.py:431-447`). Therefore adaptive variable token counts are not end-to-end integrated unless prompts are externally constructed to match selected counts.
- **Projection blocker for mixed adaptive:** `_run_pretrained_sparse_encoder()` returns `projected=None` for blocked mixed-scale cases unless specific opt-in adapters are enabled (`multiscale_patchifier.py:500-540`). SimLingo adaptive config does not enable mixed-scale adapter. Forward raises when `return_projected_tokens=True` and projected tokens missing (`754-763`). So mixed 14/28/56 adaptive configs are likely to fail explicitly (safe failure, but not supported integration).

**Implication:** Adaptive M2 exists in code paths but is not proven end-to-end in SimLingo; variable-token prompt contract is unresolved.  
**Kaggle-blocking:** YES for adaptive end-to-end claims; NO for Dense-14/placeholder contract smoke tests.

### B. Input and Tile Mapping
**Status: PARTIAL**

- **6D handling present:** encoder accepts 6D `[BS,T,NP,C,H,W]` and 5D `[BS,NP,C,H,W]`; 4D only if divisible by BS (`internvl2_model.py:299-352`). `T==1` asserted for 6D (`307`).
- **Dense-14 uses M2 6D adapter:** in dense14 mode, 6D input is validated/flattened via `adapt_simlingo_6d_to_tile_batch(expected_t=1, allow_t_gt_1=False)` and metadata checked (`309-331`).
- **Tile ordering preservation:** adapter flattens BS-major then T then NP (`simlingo_input_adapter.py:118-147`). Encoder builds `tiles_per_sample` in sample order and processes sample-by-sample (`internvl2_model.py:333-447`).
- **No silent drop/dup observed in modified path:** features are computed per tile batch and assigned per sample; mismatch raises.
- **Batching limitation remains:** dataloader and preprocess still require equal NP across batch (`internvl2_utils.py:201-214`, `datamodule.py:255-287`) and stack with `torch.stack`; variable NP is rejected, not supported.
- **Adaptive path metadata caveat:** adaptive passes original `pixel_values_tmp` plus `tiles_per_sample`; it assumes uniform NP per sample for 6D (`tiles_per_sample=[NP]*BS`) and would be ambiguous for true per-sample NP variability (not currently possible due collate stacking).

**Implication:** Fixed-NP contract is clearer/safer; variable-NP is explicitly constrained, not implemented.  
**Kaggle-blocking:** MEDIUM (blocks variable-NP/adaptive batching tests, not fixed-NP Dense-14 tests).

### C. Placeholder Contract
**Status: PASS (for modified encoder path) / PARTIAL (for full system contract)**

- **Per-sample assignment:** encoder iterates `for b in range(BS)` and selects only `input_ids[b] == IMG_CONTEXT` (`internvl2_model.py:431-447`).
- **Exact count validation:** mismatch raises `ValueError` with sample index/placeholders/visual_tokens/tiles_per_sample/seq_len (`437-444`).
- **No truncation fallback in modified path:** previous try/except truncation removed (diff in `internvl2_model.py`).
- **Cross-sample flattening removed:** no `reshape(BS*N_embed, C_embed)` assignment path remains in modified image merge.
- **Variable token counts supported by encoder logic?** Yes for the assignment/check itself (uses actual `vit_embeds_b.shape[0]` per sample) and adaptive branch returns per-sample lists. But prompt generation is not dynamic; datamodule/agent still create fixed counts from NP*256. So system-level variable-count support is incomplete.
- **Dynamic prompt construction:** Not implemented for adaptive token-count changes. Only actual NP is used (fixed 256 tokens per tile).

**Implication:** Core insertion bug is materially fixed; system still assumes fixed tokens-per-tile.  
**Kaggle-blocking:** BLOCKER for adaptive variable-count claims; not blocker for fixed-token Dense-14.

### D. Dense-14 Numerical Equivalence
**Status: PARTIAL (static reuse evidence) / NOT VERIFIED (numerical)**

- **Reused original modules in dense14 path:** `self.model.vision_model.embeddings(pixel_values_flat)`, `self.model.vision_model(... pixel_embeds=embeddings ...)`, original `self.model.pixel_shuffle(...)` (or v2 fallback for scale 0.5), and `self.model.mlp1(...)` (`internvl2_model.py:110-164`).
- **No second checkpoint in dense14 path:** uses already-loaded `self.model`.
- **Not identical to original extract_feature black box:** manual reimplementation, not direct call to `self.model.extract_feature()` in dense14 mode. This is close but not proven identical (e.g., embedding forward signature/behavior, dtype handling, config-dependent branches).
- **Embedding/positional/CLS details:** manual path relies on `vision_model.embeddings(...)` and `vision_model(...)` internals; it does not explicitly replicate all `DenseInternViTReference` manual composition checks. No runtime evidence.
- **6D adapter used:** only as validator/flatten helper in dense14 6D case (`internvl2_model.py:309-331`).
- **Vanilla path unchanged:** `vanilla` still returns `self.model.extract_feature(pixel_values_flat)` (`216-224`).

**Implication:** Static reuse is plausible; numerical equivalence remains unproven.  
**Kaggle-blocking:** HIGH for claiming equivalence; not blocker to run the comparison.

### E. Projection and LLM Contract
**Status: PARTIAL**

- **LLM hidden dim check in encoder:** compares extracted feature dim to `C_embed = inputs_embeds.shape[-1]` and raises on mismatch (`internvl2_model.py:373-421`).
- **Dense-14 projection:** uses original `mlp1` after pixel shuffle -> intended 896 for InternVL2-1B.
- **Adaptive projection contract:** adaptive path expects 2D `[N,C]` per sample and checks dim vs C_embed (`363-385`). Depends on patchifier returning projected tokens.
- **M2 patchifier contract fix:** when `return_projected_tokens=True` it returns projected tokens or raises; hidden states stored in aux (`multiscale_patchifier.py:750-766`). Default remains hidden states.
- **Approximate projection not claimed equivalent by code comments:** sparse adapter file comments state experimental/non-equivalent (`sparse_projection_adapter.py:1-13`) — good.
- **Unsupported mixed-scale projection paths:** dense guard blocks mixed-scale; mixed path only when `use_patch28_mixed_scale_adapter` and adapter available; 56 rejected in mixed projection (`multiscale_patchifier.py:500-540`, `sparse_encoder.py:522-536`).
- **SimLingo adaptive config gap:** does not enable mixed-scale projection adapter; thus mixed selection outputs likely unusable (explicit runtime error).

**Implication:** 896-d contract is checked where features are inserted; adaptive support is constrained by projection availability.  
**Kaggle-blocking:** HIGH for adaptive mixed-scale; MEDIUM for dense14.

### F. Variable-Length Processing
**Status: PARTIAL**

- **Encoder supports per-sample variable visual token lists:** adaptive branch builds `sample_features` per sample and validates counts individually (`internvl2_model.py:353-447`).
- **No variable-length attention kernel integration in SimLingo:** no FA varlen call in modified SimLingo code; extraction loops per sample/tile.
- **M2 packing metadata exists but not consumed by attention:** `pack_variable_length_tokens()`/`cu_seqlens` exist (`multiscale_patchifier.py:56-176`), and sparse encoder remains per-sample (`sparse_encoder.py:17-25,202-239`).
- **Fallback path:** per-sample/per-tile loops (correctness-first). Prevents cross-sample attention by construction.

**Implication:** Variable-length at insertion level is partially supported; efficient packed varlen attention is not.  
**Kaggle-blocking:** BLOCKER for FA-varlen claim; not blocker for correctness-first adaptive smoke test.

### G. Gradient Flow and Training
**Status: NOT VERIFIED / PARTIAL**

- **No explicit detach/no_grad added in modified SimLingo paths** (diff inspection). But runtime gradient behavior not tested.
- **Adaptive uses M2 patchifier module calls:** gradients could flow through patchifier/encoder/projections depending on module states, but no training test.
- **Selection heads/scoring:** in M2 patchifier, scores are computed (`split_scores/merge_scores`) and passed to selection; selection uses score-based top-k/budget logic (`selection.py`) which likely includes discrete choices. Gradient path to decision head is not proven by this review.
- **Training/inference prompt/token contracts diverge for adaptive:** training dataloader and agent both fixed token count to actual NP*256, not adaptive-selected count.
- **No backward/optimizer tests executed.**

**Implication:** Gradient flow to SPLIT decision head is unproven.  
**Kaggle-blocking:** HIGH for training claims.

### H. Vanilla Compatibility and Model Loading
**Status: PASS (static) / PARTIAL**

- **Vanilla default preserved:** `vision_tokenizer_mode` defaults to `"vanilla"` (`internvl2_model.py:17-24`, `vlm.py:27-31`).
- **Vanilla extraction unchanged:** returns `self.model.extract_feature(pixel_values_flat)` (`internvl2_model.py:220-224`).
- **No second InternVL2 load in modified code:** dense/adaptive paths reuse `self.model`; patchifier receives existing `vision_model/mlp1`.
- **Potential risk:** lazy import of drivesplit from nested SimLingo path mutates `sys.path` at runtime (`internvl2_model.py:55-70,309-323`) — side effect, but small.
- **Potential behavior change:** mismatch now raises instead of truncating (intentional safety improvement; can break previously-silent bad batches).
- **VLM unfreezes `mlp1` as before** (`vlm.py` unchanged in that region).

**Implication:** Vanilla likely preserved; runtime regression still needs Kaggle smoke test.  
**Kaggle-blocking:** MEDIUM.

### I. FlashAttention
**Status: NOT IMPLEMENTED / NOT PROVEN**

- No FlashAttention varlen kernel calls found in modified SimLingo integration. M2 sparse encoder docstring and code remain per-sample loop (`sparse_encoder.py:17-25,202-239`).
- `cu_seqlens`/packing metadata helpers exist (`multiscale_patchifier.py:56-176`) but are not evidence of attention-kernel consumption.
- Report correctly states unsupported/not claimed.

**Implication:** FA varlen claim unsupported.  
**Kaggle-blocking:** BLOCKER only if FA varlen is a required claim.

## 3. Tests and Kaggle Runner Review

### `tests/test_phase1_tile_placeholder_contract.py`
- **Real implementation exercised:** Yes, loads real `LingoInternVLModel.replace_placeholder_tokens` by file import; uses fake model/processor.
- **Mock/synthetic:** heavy mocks (fake tokenizer/processor/model/extract_feature).
- **Covers:** per-sample assignment, no leakage, mismatch exception with sample/counts, no truncation, 5D input, 4D indivisible rejection.
- **Missing:** real SimLingo collate/prompt construction, real InternVL2 `extract_feature`, real dtype/device/bfloat16, real waypoint+image mixed prompt case.
- **Validity:** good for the specific Phase 1 bug.

### `tests/test_phase2_dense14_m2_integration.py`
- **Real implementation exercised:** partially (calls `_get_vision_tokenizer_mode`, `_extract_visual_features`, `replace_placeholder_tokens`).
- **Mock/synthetic:** fake InternVL model; fake embeddings produce tiny 4-token grids (not 256). Pixel shuffle is monkeypatched/overridden in insertion test.
- **Integration coverage:** does not test real M2 adapter usage effect on outputs, real InternViT equivalence, real 896-d projection, or real SimLingo dataloader/agent.
- **Dense-14 equivalence:** only a skipped placeholder test `test_dense14_runtime_equivalence_against_vanilla_kaggle`.
- **Validity:** checks control flow (vanilla calls extract_feature; dense14 avoids it) but not scientific equivalence.

### `tests/test_phase3_adaptive_m2_contract.py`
- **Real implementation exercised:** mode validation and adaptive branch in `replace_placeholder_tokens` with fake patchifier.
- **Mock/synthetic:** patchifier fully fake; returns fixed 3 tokens always; no real selection, no real M2 patchifier, no real projection, no rho effect.
- **Covers:** per-sample variable count insertion/no leakage/mismatch.
- **Missing:** real M2 selection/rho/budget, 14/28/56 behavior, projection compatibility, prompt-count generation, gradient flow.
- **Validity:** limited to insertion mechanics only.

### `scripts/kaggle_drivesplit_simlingo_validation.py`
- **Runs mocked tests:** yes, the three phase tests.
- **Real dense14 check:** compares `model.extract_feature(flat)` (vanilla) vs `inst._extract_visual_features(flat)` in dense14 mode on same loaded model/input. Good baseline check.
- **Gaps:** does not run real placeholder insertion; does not test datamodule/agent prompt builders; does not test adaptive mode; no rho/budget tests; no gradient/backward; no memory/FPS; no waypoint metrics; no per-sample isolation with real model; no 6D/5D through full `replace_placeholder_tokens` using real `processor/tokenizer`.
- **Model load:** loads one model once (good).

## 4. Severity-Ranked Findings

### BLOCKER
1. **Adaptive end-to-end prompt/token-count contract unresolved (system-level).**  
   - Evidence: fixed prompt counts `num_image_tokens_total = NP*256` (`datamodule.py:301-303`) and agent `num_patches_all = int(processed_image.shape[1])` then `* num_image_token` (`agent_simlingo.py:634-641`); encoder raises on mismatch (`internvl2_model.py:437-444`).  
   - Impact: adaptive variable token counts cannot flow through existing SimLingo prompt construction. Any adaptive config producing !=256 tokens/tile fails. Blocks adaptive end-to-end claim.

2. **Adaptive mixed-scale projection likely unsupported in current SimLingo wiring.**  
   - Evidence: adaptive config sets no sparse/patch28 mixed projection adapters (`internvl2_model.py:74-96`); M2 encoder returns projected None for blocked mixed-scale unless adapters enabled (`multiscale_patchifier.py:500-540`); forward raises when projected requested but missing (`754-763`).  
   - Impact: real adaptive 14/28/56 selection may fail at projection stage. Blocks adaptive runtime validation beyond specially constrained cases.

### HIGH
3. **Dense-14 equivalence not numerically proven; manual path differs from original extract_feature.**  
   - Evidence: dense14 uses manual embedding/encoder/pixel-shuffle/mlp1 sequence (`internvl2_model.py:110-164`) instead of `extract_feature()`; no runtime diff captured.  
   - Impact: cannot claim "numerically identical" yet.

4. **No gradient-flow/training validation for M2/SPLIT path.**  
   - Evidence: no backward tests; selection logic is discrete/budgeted (`selection.py`), adaptive uses patchifier but no training contract.  
   - Impact: cannot support training claims.

5. **Tests do not validate real SimLingo integration.**  
   - Evidence: all new unit tests use mocks; Kaggle runner only mocked tests + one dense14 feature extraction comparison.  
   - Impact: major integration regressions may pass.

### MEDIUM
6. **Variable NP only rejected, not supported; prompt system still fixed 256 tokens/tile.**  
   - Evidence: `internvl2_utils.py:201-214`, `datamodule.py:255-287`, `agent_simlingo.py:634-641`.

7. **Dense-14 fallback pixel shuffle only supports scale 0.5 and assumes square grid.**  
   - Evidence: `internvl2_model.py:139-164`.

8. **Lazy sys.path mutation for drivesplit imports.**  
   - Evidence: `internvl2_model.py:55-70,309-323`.

9. **Pre-existing Windows `fcntl` issue untouched (known).**  
   - Evidence: prior baseline; not fixed.

### LOW
10. **Report contains stale/contradictory sections (Phase 1 "NOT STARTED" then implemented; Final status says "NO" while later sections show partial implementation).**  
    - Evidence: `DRIVESPLIT_SIMLINGO_IMPLEMENTATION_REPORT.md:131-147,278-325,419-428`.

## 5. Final Decision

1. **Is current implementation ready for Kaggle validation?**  
   - **PARTIAL YES for limited smoke validation (Phase 1 contract + Dense-14 feature equivalence check).**  
   - **NO for adaptive end-to-end / training / FA varlen / performance-driving claims.**

2. **Blockers before Kaggle?**  
   - For **adaptive end-to-end**: YES (Blockers 1-2).  
   - For **limited Dense-14 smoke test**: no code blocker identified by static review, but equivalence is unproven.

3. **Exact tests to run in Kaggle now (limited):**  
   - `pytest -q tests/test_phase1_tile_placeholder_contract.py tests/test_phase2_dense14_m2_integration.py tests/test_phase3_adaptive_m2_contract.py`  
   - `python scripts/kaggle_drivesplit_simlingo_validation.py --run-mocked --run-real-dense14 --model-id OpenGVLab/InternVL2-1B --device cuda --out /kaggle/working/drivesplit_simlingo_kaggle_validation_report.json`  
   - Manual real-model `replace_placeholder_tokens` check (vanilla/dense14) with correct NP*256 IMG_CONTEXTs and an intentional mismatch case.

4. **Additional tests that should be written:**  
   - Real `replace_placeholder_tokens` with real InternVL2 processor/tokenizer/model (not mocks).  
   - Dense-14 vs vanilla full `replace_placeholder_tokens` output diff (same prompt/pixel_values).  
   - Agent prompt construction test for actual NP (non-hardcoded).  
   - Datamodule collate small integration test for actual NP token count / mismatch rejection.  
   - Adaptive mode test with real M2 patchifier + supported projection config (rho=1.0 dense-equivalent case first).  
   - Adaptive mismatch test where prompt count != selected token count.  
   - Gradient/backward smoke test (dense14 and adaptive-supported config).  
   - No-second-model-load/object-identity test.

5. **Exact files/functions needing changes (if fixing blockers):**  
   - `third_party/simlingo/simlingo_training/models/encoder/internvl2_model.py` — `_get_m2_patchifier()`, `_extract_visual_features_adaptive_m2()`, adaptive config/projection support.  
   - `third_party/simlingo/simlingo_training/dataloader/datamodule.py` — prompt image-token budgeting for adaptive/variable-count.  
   - `third_party/simlingo/team_code/agent_simlingo.py` — prompt IMG_CONTEXT count for adaptive/variable-count.  
   - `third_party/simlingo/simlingo_training/utils/internvl2_utils.py` — only if variable-NP batching support is required (currently explicit rejection).  
   - `drivesplit/vision/multiscale_patchifier.py` / `drivesplit/vision/sparse_encoder.py` — only if adaptive mixed-scale projection support must be enabled end-to-end (with strict supported-config validation).

6. **Scientific claims currently supportable by source inspection:**  
   - Phase 1 placeholder insertion is per-sample and mismatch raises (code evidence).  
   - Vanilla remains default mode.  
   - Dense-14 path reuses already-loaded original InternVL2 modules in code.  
   - M2 patchifier performs pre-ViT selection before encoder in its own forward path.  
   - FA varlen is not implemented/proven; per-sample fallback exists.

7. **Claims requiring runtime experiments/driving evaluation:**  
   - Dense-14 numerical equivalence to Vanilla (max abs diff).  
   - Adaptive end-to-end correctness in SimLingo.  
   - Any latency/FPS/memory improvement.  
   - Any waypoint L2/ADE/FDE impact.  
   - Gradient-flow/training stability.  
   - FA varlen performance/correctness (if ever implemented).

## 6. Git Safety Verification (post-review)

Will be recorded after this file is created: only `DRIVESPLIT_SIMLINGO_READ_ONLY_REVIEW.md` should be newly added. No other files modified. No git-state-changing commands used.
