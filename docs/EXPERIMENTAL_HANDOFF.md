# DriveSPLIT Experimental Integration Handoff

Status: complete handoff for the published `experimental` branch

This document is the operational handoff for the integrated M2/M3/M6
experimental path. It records what is implemented, what was actually executed,
what the measurements mean, how to reproduce them, and what remains deliberately
out of scope. It is the source of truth for the current experimental result;
planning documents and notebook output must not be read as evidence of a result
that is not recorded here.

## 1. Scope and provenance

| Item | Value |
|---|---|
| Repository | `Ahmed-fall/Carla-Draft` |
| Published branch | `experimental` |
| Protected baseline | `m6` (preserved separately; no changes made) |
| Experimental head at handoff | recorded by the handoff commit |
| SimLingo source revision | `743b243afd6cf5ff51b9fa1f8cac86f22d569684` |
| Official checkpoint revision | `26c7c89e797d4e25bbf640013317af8da26a5454` |
| Kaggle kernel | `amr120230247/drivesplit-m6-m2-optimized-validation-v1` |
| Validated Kaggle version | 3 (`COMPLETE`) |
| Hardware | Tesla T4 |
| Runtime | Python 3.13.16, Torch 2.11.0+cu130 |
| Precision/attention | FP16, eager attention, FlashAttention disabled |
| Batch/warmup/seed | 1 / 20 / 42 |

The package and results are published in Git. The package metadata intentionally
records source commit `a95b5747a051b7040cbd2fbeac2abab231b383d9`, the source tree
from which the final package was rebuilt. The package ZIP itself is committed by
the later artifact-alignment commit. This distinction is provenance, not a model
or source-code divergence.

Protected M6 baseline verification:

```text
m6 HEAD = 6ed60d93d4ab1ce15b8a53d9f213624b27fef3a7
```

## 2. Executive result

The experimental model runs real SimLingo inference on five smoke frames and on
100 selected frames on Kaggle. The full Version 3 comparison completed all
available inference gates:

- vanilla inference: 100/100;
- dense-14 numerical-equivalence path: 100/100;
- adaptive restricted 14/28 paths at rho `1.0`, `0.85`, `0.70`, `0.50`, and
  `0.35`: 100/100 each;
- dynamic placeholder compaction, attention-mask and position-ID checks: passed;
- autoregressive generation and teacher-forced execution paths: exercised by the
  validation runner;
- actual pre-ViT reduction: observed at the InternViT input;
- profiling records: exported for every completed comparison row.

The important limitation is that M2's current learned-token bridge preserves
`256` projected tokens per tile. Therefore two tiles still produce `512` LLM
image tokens even when the number of pre-ViT visual tokens is reduced. This is
not evidence that pre-ViT compression failed. It is a separate limitation of the
current projection/adapter stage. The experiment demonstrates pre-ViT reduction,
but does not demonstrate end-to-end LLM-token compression or a total-latency
win.

No trained M2 splitter or Patch28-to-MLP1 adapter checkpoint was found or used.
The sparse projection compatibility path is structural/untrained. Training,
full PPO/Lagrangian optimization, CARLA closed-loop validation, and the full 10K
candidate benchmark remain future work.

## 3. Repository architecture

### M6 data and measurement layer

- The 10K manifest and selective extraction procedures define the reproducible
  frame set and provenance.
- The shared DataLoader supplies RGB, measurements, command and waypoint data.
- The CUDA profiler records matched wall time, allocated/reserved/peak memory,
  CPU bridge spans, GPU stage spans, token counts and output metrics.
- Cached vanilla predictions and the 64-column experiment schema remain the M6
  benchmark contract.

Relevant areas include `dataloader/`, `scripts/`, `configs/`, M6 benchmark
utilities and the manifest-driven validation entry points. The original `m6`
branch was not changed.

### M2 visual path

M2 supplies the multi-scale image path:

1. coarse/fine patchification and patch embeddings;
2. positional encoding and mixed-scale sparse ownership;
3. speed-aware/command-aware split decisions and budgeted quadtree selection;
4. sparse InternViT feature extraction;
5. projection and token assembly into the SimLingo visual bridge;
6. split-decision presets, Patch56/Patch28 support and NavInput v2-compatible
   inputs.

The optimization work in this branch adds vectorized ownership/indexing, tensor
path cleanup, optional stage timing and the independent ablation runner. It does
not alter the architecture or numerical-equivalence tolerances.

### SimLingo integration

The external SimLingo source stays external. `scripts/prepare_simlingo_external.py`
clones or prepares the pinned source, installs the runtime hooks and verifies the
revision. `drivesplit/integration/simlingo_hooks.py` handles placeholder
compaction and dynamic insertion for generation and teacher forcing. The hooks
preserve vanilla behavior when adaptive mode is disabled and enforce safety gates
for unsupported projection configurations, token mismatches, mask lengths and
position IDs.

### Kaggle package and notebook

- Notebook: `notebooks/experimental/DriveSPLIT-M2-Adaptive-Kaggle.ipynb`
- Runner: `scripts/run_kaggle_real_adaptive.py`
- Validation entry point: `scripts/kaggle_drivesplit_adaptive_validation.py`
- External preparation: `scripts/prepare_simlingo_external.py`
- Package README: `README-KAGGLE-EXPERIMENTAL.md`
- Package: `dist/DriveSPLIT-Experimental-Kaggle.zip`
- Results archive: `dist/DriveSPLIT-M2-optimized-v3-results.zip`

The notebook performs preparation and then calls the actual comparison runner;
it is not a preparation-only notebook. It expects official assets to be fetched
inside Kaggle and does not contain credentials, raw dataset archives, model
weights or the full 10K prediction archive.

## 4. Component readiness matrix

| Component | Status | Evidence/notes |
|---|---|---|
| Multi-scale patchification | Implemented and exercised | M2 implementation; used by dense/adaptive paths |
| Coarse/fine embeddings | Implemented and exercised | M2 modules; dense14 gate passed |
| Positional encoding | Implemented and exercised | Sparse positional assembly is profiled |
| Variable pre-ViT visual tokens | Implemented and exercised | Counts change with rho; see results |
| Pre-ViT sparse InternViT integration | Implemented and exercised | Real Kaggle path, not a mock |
| Faithful budgeted quadtree selection | Implemented and exercised | Adaptive rows passed |
| Speed/command-aware splitting | Implemented | Driven by NavInput-compatible inputs |
| Decision-head presets | Implemented | M2 presets available; no claim of trained policy |
| Dense-14 path | Implemented and checked | Numerical equivalence passed on 100 frames |
| Restricted 14/28 adaptive path | Implemented and checked | All five rho values completed 100/100 |
| SimLingo input adapter | Implemented and exercised | External call-site hooks installed |
| Sparse projection compatibility adapter | Implemented, untrained | Keeps fixed 256 projected tokens/tile |
| Patch28-to-MLP1 learned adapter | Source/plumbing only | No trained checkpoint found or used |
| Dynamic placeholder compaction | Implemented and checked | Generation and teacher-forced paths gated |
| Attention masks/position IDs | Implemented and checked | Length/insertion validations exported |
| PPO training | Not validated | Training entry points/plans exist; not launched |
| Lagrangian budget control | Not validated | No trained policy or optimization run claimed |
| APT baseline | Not validated in this integration | No result claimed |
| LoFi baseline | Not validated in this integration | No result claimed |
| ToMe baseline | Not validated in this integration | No result claimed |
| Log-Bias baseline | Not validated in this integration | No result claimed |
| Causal evaluation | Not completed | Existing reporting infrastructure is not a causal claim |
| Shared M6 DataLoader | Reused | Manifest-driven, selective data path |
| M6 CUDA profiler | Reused and extended | CPU/GPU spans and memory exported |
| Trained splitter checkpoint | Not available | Must be obtained or trained before policy claims |

“Implemented” means code exists and the relevant validation path exercised it;
it does not mean that the component is trained, statistically qualified or
ready for production deployment.

## 5. What changed for the optimized experimental path

The optimization commits target overhead in the existing M2 path:

- `a6f8160` — optimize M2 inference tensor paths and stage timing;
- `9d29f08` — add M2 optimization ablation and stage metrics;
- `8a11093` — correct vectorized mixed-scale ownership indexing;
- `c799edc` — correct visual bridge timing span;
- `1b9ae1a` — add independent M2 optimization ablations and stage metrics;
- `ec53bdb` — align package metadata with the published tree.

The ablation modes are independent comparisons, not cumulative causal claims:

- reference;
- all optimized;
- embedding-only;
- selection-only;
- positional-only;
- projection-only.

They are useful for locating overhead but are too small and noisy to establish a
general speedup. No architecture, equivalence tolerance or adaptive decision
rule was weakened to improve a benchmark number.

## 6. Version 3 protocol and actual results

Version 3 used the same real frame set, checkpoint, source revision and runtime
settings for all paths. It ran 20 warmups, then 100 measured frames with batch
size 1 on a Tesla T4. Times below are milliseconds per frame; `wall` is the
matched wall-clock measurement and `total` is the runner's total stage measure.
`ViT` is the actual pre-ViT visual-token count. `LLM` is the number of projected
image tokens inserted into SimLingo.

| Path | rho | ViT tokens | LLM tokens | wall mean | total mean | FPS | peak MiB | path ADE/FDE | speed ADE/FDE* |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Vanilla | — | — | — | 2193.299 | 2189.143 | 0.455934 | 2073.798 | — | — |
| Dense-14 | — | 1024 | 512 | 2191.105 | 2186.840 | 0.456391 | — | 0 / 0 | — |
| Adaptive | 1.00 | 1024 | 512 | 2346.286 | 2342.224 | 0.426205 | 2177.126 | 0.002001 / 0.004266 | 0.018758 / 0.038474 |
| Adaptive | 0.85 | 871 | 512 | 2287.730 | 2283.621 | 0.437115 | 2177.124 | 0.094357 / 0.186803 | 1.115678 / 2.445936 |
| Adaptive | 0.70 | 718 | 512 | 2277.877 | 2273.535 | 0.439005 | 2177.104 | 0.155661 / 0.349716 | 1.333044 / 2.728455 |
| Adaptive | 0.50 | 511 | 512 | 2229.713 | 2225.627 | 0.448488 | 2173.779 | 0.370477 / 0.821922 | 2.418013 / 5.133097 |
| Adaptive | 0.35 | 358 | 512 | 2314.372 | 2310.283 | 0.432083 | 2173.779 | 0.640816 / 1.263102 | 3.337070 / 7.113711 |

\* The paired speed ADE/FDE columns are relative to the valid reference-output
comparison. Ground-truth speed labels were available for 87/100 frames; those
labels are reported separately below and must not be confused with the paired
output deltas.

### Paired comparison deltas

Relative to vanilla, mean paired total-time deltas were:

| Path | Paired total delta (ms) |
|---|---:|
| Dense-14 | -2.302 |
| Adaptive rho 1.00 | +153.081 |
| Adaptive rho 0.85 | +94.478 |
| Adaptive rho 0.70 | +84.392 |
| Adaptive rho 0.50 | +36.485 |
| Adaptive rho 0.35 | +121.140 |

The current system therefore proves functional compression before the ViT, not
an end-to-end latency improvement. Selection, projection, sparse assembly and
bridge overhead remain significant.

### Ground-truth speed reference labels

Valid labels existed for 87/100 frames. Ground-truth speed ADE/FDE means were:

| Path | ADE | FDE |
|---|---:|---:|
| Vanilla | 3.129540 | 6.116020 |
| Dense-14 | 3.129540 | 6.116020 |
| Adaptive rho 1.00 | 3.128710 | 6.114620 |
| Adaptive rho 0.85 | 3.887320 | 7.700060 |
| Adaptive rho 0.70 | 3.976010 | 7.622090 |
| Adaptive rho 0.50 | 4.736890 | 9.128870 |
| Adaptive rho 0.35 | 5.537690 | 10.972190 |

### Five-frame and ablation observations

The notebook also completed the five-frame smoke path and a five-frame
optimization ablation. Raw wall means in that independent run were:

| Mode | Wall mean (ms) |
|---|---:|
| Reference | 2199.820 |
| All optimized | 2231.542 |
| Embedding-only | 2691.806 |
| Selection-only | 2996.131 |
| Positional-only | 2429.462 |
| Projection-only | 2609.438 |

These small-run values are diagnostic observations only. They should not be
reported as statistically stable speedups.

## 7. Stage-level bottleneck evidence

The representative rho `0.35` per-tile GPU stage record contained:

| Stage | GPU ms |
|---|---:|
| Selection | 39.6413 |
| InternViT encoder | 27.0355 |
| Projection | 55.6945 |
| Pretrained MLP1 | 0.3698 |
| Sparse projection adapter | 0.2879 |
| Token gather/assembly | 0.2507 |
| Sparse positional assembly | 4.1991 |
| Embedding | 6.3839 |
| Decision | 1.4459 |
| Positional embeddings | 0.0622 |
| Sparse encoder | 87.6207 |

Some records are nested spans; they must not be added as if independent. The
exported records also include `feature_bridge_cpu_ms`,
`placeholder_compaction_cpu_ms`, `image_token_insertion_cpu_ms`, selection
records, CPU/GPU stage maps, attention-mask lengths, position-ID lengths,
placeholder counts before/after, visual counts and pre-ViT counts.

## 8. Token and projection interpretation

The current result has two distinct compression metrics:

1. **Pre-ViT compression:** the number of tokens delivered into the sparse
   InternViT path changes from 1024 at dense/rho 1.0 to 358 at rho 0.35. This
   is actual and measured.
2. **LLM compression:** the current bridge projects a fixed 256 tokens per tile;
   two tiles therefore produce 512 LLM image tokens for every adaptive row.
   There is no demonstrated LLM-token reduction in this experiment.

Do not compare an unchanged `512` LLM count to the pre-ViT count and conclude
that the splitter did nothing. Conversely, do not claim LLM compression or
end-to-end speedup from the pre-ViT reduction alone.

The old `SparseProjectionAdapter` is an untrained compatibility projection. The
new Patch28-to-MLP1 adapter is the learned-adapter design intended to preserve
the SimLingo MLP1 interface while accepting mixed-scale features. It is present
as source/plumbing, but no trained adapter checkpoint exists in the inspected
M2 branches/repository and none was used for Version 3. The trained-checkpoint
gate must remain explicit in future training/inference runs.

## 9. Data quality note: anomalous ego speed

The five-frame manifest includes:

```text
sample_id = 7bfb78474c7b4317f1f59d18
frame     = 29
command   = 6
manifest speed = 232.1324920654297
```

Inspection of the original measurement file shows the manifest value is the
copied junction-distance field, while the actual ego-speed measurement is
`15.742525100708008 m/s`. The large value is a dataset/manifest field-selection
anomaly, not a reason to silently clip or rewrite the canonical 10K manifest.

Handling rule:

- keep RGB and measurements mandatory;
- record missing commentary explicitly;
- do not fabricate commentary;
- allow generation without reference commentary where supported;
- use generated commentary for self-reinjection only where the test specifies
  it;
- exclude missing reference commentary from commentary-dependent evaluation;
- preserve the canonical manifest and report the anomaly in provenance;
- for future speed-conditioned training/evaluation, use the verified speed field
  and add a validation rule for implausible unit/field mismatches.

The anomaly must be fixed in a derived preprocessing view or explicit schema
revision, never by mutating the canonical manifest in place.

## 10. Package and result provenance

Published package:

```text
dist/DriveSPLIT-Experimental-Kaggle.zip
SHA-256 71e9f76f80f80513c5750b293e83323b534c6173bd7716d03e65c8eeb4c28e86
```

Published Version 3 result archive:

```text
dist/DriveSPLIT-M2-optimized-v3-results.zip
SHA-256 b2757ae10c301182e88d11e668147834378033b9f8f9713dce8ddebb6d8479b3
```

The result archive contains:

- `comparison_100.json`;
- `partial_100.json`;
- `smoke_5.json`;
- `optimization_ablation_5.json`;
- `optimization_statistics.json`;
- ten selection-overlay SVGs, two tiles per adaptive budget.

The final package contains the notebook, source modules, external preparation
script, integration hooks, configuration, manifest, validation scripts, pinned
requirements and README. It does not contain raw dataset archives, model
weights, credentials or the full 10K prediction archive. The notebook downloads
official assets from within Kaggle and mounts both required data inputs.

## 11. Reproduction

From a clean checkout of the published branch:

```powershell
git clone https://github.com/Ahmed-fall/Carla-Draft.git
cd Carla-Draft
git checkout experimental
python -m pytest -q
```

Expected repository suite at handoff:

```text
574 passed, 31 skipped, 32 warnings in 26.63s
```

To inspect package provenance and verify the archive:

```powershell
Get-FileHash dist/DriveSPLIT-Experimental-Kaggle.zip -Algorithm SHA256
Get-FileHash dist/DriveSPLIT-M2-optimized-v3-results.zip -Algorithm SHA256
```

For Kaggle, upload the package dataset used by the notebook, attach the existing
private SimLingo data dataset and run
`notebooks/experimental/DriveSPLIT-M2-Adaptive-Kaggle.ipynb`. Keep the source
revision, checkpoint revision, runtime flags, seed, warmups and manifest fixed
when comparing paths. The notebook should be treated as failed if it stops at
`prepared`; valid completion must export `vanilla_passed`, `dense14_passed`,
`adaptive_passed` and `validation_completed`.

## 12. Safety gates and invariants

The following gates are part of the experiment, not optional diagnostics:

- source revision must equal the pinned SimLingo revision;
- checkpoint identity must be present and recorded;
- unsupported projection configurations must fail clearly;
- placeholder count must agree with the compacted visual-token count;
- image insertion must preserve text-token order;
- attention-mask and position-ID lengths must match the assembled sequence;
- dense14 must remain numerically equivalent within the existing tolerance;
- vanilla mode must not install or use adaptive replacement behavior;
- RGB and required measurement inputs must be present;
- missing commentary must be represented as missing, never synthesized as a
  reference label;
- no result may be marked `validation_completed` when only preparation ran;
- the protected `m6` branch and its benchmark artifacts must remain unchanged.

## 13. What is not proven

The following claims are intentionally not made:

- that the current untrained splitter is a learned optimal policy;
- that the current bridge reduces LLM image-token count;
- that adaptive inference reduces total latency on a T4;
- that any one five-frame ablation establishes a causal optimization effect;
- that PPO or Lagrangian budget control has converged;
- that APT, LoFi, ToMe or Log-Bias baselines have been fairly benchmarked here;
- that the result transfers to CARLA closed loop;
- that the 10K candidate benchmark has been rerun with the experimental model;
- that a trained Patch28 adapter checkpoint exists;
- that missing commentary can be replaced by a fabricated reference.

## 14. Recommended next execution order

1. Obtain or train a real Patch28-to-MLP1 adapter using feature-space
   distillation against the frozen vanilla visual bridge. Save the checkpoint
   with source revision, checkpoint revision, config, seed, manifest and hashes.
2. Keep InternViT and the LLM frozen for the first adapter study. Use disjoint
   training/validation frames from the M6 manifest and log the full 64-column
   schema plus token counts and stage timings.
3. Re-run dense14 equivalence with the trained adapter before any adaptive
   claim. Fail closed on numerical drift, mask mismatch or placeholder mismatch.
4. Re-run the five-frame and 100-frame adaptive grid with matched vanilla and
   trained-adapter checkpoints. Report pre-ViT and LLM compression separately.
5. Optimize the fixed-token bridge only after its accuracy and equivalence
   behavior are measured. A future variable-LLM-token design requires a new
   explicit interface contract and fresh safety gates.
6. Add PPO/Lagrangian training only after supervised/feature-distillation
   behavior is stable. Record policy seeds and budget constraints separately.
7. Run APT/LoFi/ToMe/Log-Bias and causal analyses under a frozen protocol.
8. Only then consider full 10K inference, CARLA runtime and larger GPU studies.

Do not start training or the full 10K benchmark from this handoff without
freezing the next experiment's checkpoint, split, configuration and evaluation
contract.

## 15. Final handoff checklist

- [x] Experimental branch renamed to `experimental` and published.
- [x] Original `m6` branch preserved.
- [x] M2/M3/M6 integration source published.
- [x] External SimLingo kept separate and pinned.
- [x] Real Kaggle Version 3 inference completed.
- [x] Vanilla, dense14 and all requested adaptive budgets measured.
- [x] Pre-ViT and LLM token counts reported separately.
- [x] Dynamic masks, position IDs and insertion gates retained.
- [x] GPU timing, FPS and memory records exported.
- [x] Results archive published with SHA-256.
- [x] Kaggle package published with SHA-256.
- [x] Full local repository suite passing.
- [x] No credentials, weights, raw 18 GB data or full 10K archive published.
- [x] Training, PPO, CARLA and full 10K follow-up explicitly deferred.

The next owner can reproduce the current result from the `experimental` branch,
the published package, the Version 3 result archive and the pinned external
revisions without relying on an inaccessible local Windows path.
