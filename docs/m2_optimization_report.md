# DriveSPLIT M2 optimization report

## Scope

This report covers the separate experimental branch
`codex/experimental-m2-m3-integration`. The protected `m6` branch remains at
`6ed60d9`. The current M2 projection is the structural, untrained
`Patch28ToMLP1Adapter`; no trained adapter checkpoint was found in the local
repository, fetched branches, or tracked artifacts. The existing M6 benchmark
checkpoint remains the SimLingo revision
`26c7c89e797d4e25bbf640013317af8da26a5454`.

## Measured baseline before optimization

The matched 100-frame T4 comparison already completed on the M6-reuse kernel
provides the before values. It used seed 42, batch size 1, FP16, eager
attention, the pinned SimLingo source revision
`743b243afd6cf5ff51b9fa1f8cac86f22d569684`, and the same first 100 manifest
frames. Adaptive rho=.35 measured 358 pre-ViT spatial tokens per tile but the
fixed projection contract still inserted 512 LLM image tokens per two-tile
sample. Mean wall time was 2297.31 ms (0.4353 FPS), peak allocated VRAM was
2171.46 MiB, and path ADE/FDE versus vanilla was 0.7372/1.3016.

The prior full table is retained in
`docs/experimental_m6_m2_results.md` and in
`dist/DriveSPLIT-M6-M2-comparison-results.zip`.

## Implemented changes

Commit `a6f8160` adds opt-in inference optimizations without changing the
selection, projection, placeholder, or LLM token contracts:

- use the existing patch-only embedding API and avoid constructing discarded
  CLS/position sequences for all three scales;
- cache static scale-specific positional embeddings during inference;
- replace Python child-index loops with device-native index construction;
- add a vectorized sparse positional assembly path;
- batch Patch-28 adapter evaluation instead of invoking it once per output
  group;
- record CPU stage spans and CUDA event spans without adding a synchronization
  solely for diagnostics.

The reference paths remain available with `optimized_inference=false`.

The notebook commit `9d29f08` runs a same-five-frame reference/optimized
ablation, then the full matched 100-frame optimized comparison at rho values
1.0, .85, .70, .50, and .35. It exports `stage_cpu_ms` and `stage_gpu_ms` for
embedding, decision, selection, sparse positional assembly, InternViT,
projection, and the existing M6 LLM spans.
The current notebook also runs embedding, selection, positional assembly, and
projection as separate five-frame ablation modes. The runtime records token
gathering, sparse projection adapter, pretrained MLP1, placeholder compaction,
and image-token insertion separately when the new package is executed.

## Correctness evidence

After the changes, the local full suite passed **574 tests**, with **31
skipped** and **32 warnings**. New tests compare optimized sparse positional
assembly and mixed 14/28 projection against the retained reference path.
The reporting tests also verify percentile/bootstrap output and that selection
overlays are generated only from recorded M2 coordinates.

## GPU results

Kaggle Version 2 completed on a Tesla T4 with FP16, eager attention, FlashAttention
disabled, batch size 1, seed 42, 20 warmups, and the pinned revisions above.
The corrected five-frame smoke and reference/optimized ablation passed. The
full matrix completed 100/100 frames for vanilla, dense-14, and all five
adaptive budgets.

The previous 100-frame result is the before measurement; the new Version 2
archive is the after measurement. `patchifier_ms` is the same inclusive
two-tile bridge span in both runs. It is not an exclusive GPU kernel time.

| route | pre-ViT tokens/tile | LLM image tokens | before wall ms | after wall ms | before FPS | after FPS | after peak alloc MiB | after path ADE/FDE | after speed ADE/FDE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vanilla | 1024 (dense reference) | 512 | 2001.73 | 2058.76 | 0.4996 | 0.4857 | 2073.80 | — | — |
| dense14 | 1024 | 512 | 2002.17 | 2054.61 | 0.4995 | 0.4867 | 2073.81 | 0 / 0 | 0 / 0 |
| adaptive 1.00 | 1024 | 512 | 2613.19 | 2229.53 | 0.3827 | 0.4485 | 2177.13 | 0.0020 / 0.0043 | 0.0188 / 0.0385 |
| adaptive .85 | 871 | 512 | 2516.91 | 2160.47 | 0.3973 | 0.4629 | 2177.13 | 0.0862 / 0.1800 | 1.0942 / 2.3429 |
| adaptive .70 | 718 | 512 | 2583.12 | 2087.50 | 0.3871 | 0.4790 | 2177.12 | 0.1789 / 0.3606 | 1.5258 / 3.1540 |
| adaptive .50 | 511 | 512 | 2455.00 | 2075.81 | 0.4073 | 0.4817 | 2177.10 | 0.3256 / 0.7498 | 2.4436 / 5.3904 |
| adaptive .35 | 358 | 512 | 2297.31 | 2169.87 | 0.4353 | 0.4609 | 2173.78 | 0.6157 / 1.5857 | 3.6240 / 7.9745 |

The optimized implementation materially reduces the M2 visual bridge cost. On
the full run, inclusive patchifier time changed from 778.53 to 351.51 ms at
rho=1.0, 667.15 to 275.26 ms at .85, 593.14 to 242.79 ms at .70, 481.39 to
177.17 ms at .50, and 414.94 to 146.04 ms at .35. However, the fixed 512-token
LLM projection/decode contract remains the dominant end-to-end cost. The
optimized adaptive routes are still not faster than the new vanilla control at
every budget, so this is a visual-stage latency improvement, not a claimed
overall speedup.

The five-frame reference/optimized ablation measured 581.54 -> 242.51 ms
inclusive patchifier time and 2464.10 -> 2023.19 ms wall time at rho=.70. Its
per-tile CUDA stage means after optimization were approximately: embedding
2.86 ms, decision 0.66 ms, selection 25.17 ms, sparse positional assembly
2.06 ms, InternViT 32.69 ms, and projection 55.78 ms. The two-tile sums explain
the larger inclusive bridge span. These records are in
`optimization_ablation_5.json`.

The output archive is
`dist/DriveSPLIT-M2-optimized-100-results.zip` with SHA-256
`3a99640682c32529d5832a59f27d52492e0f95b13c46b545a8aa9f160c686591`.

## Version 3 refreshed T4 run

Version 3 completed on Kaggle with the same T4/FP16/eager/no-FlashAttention
configuration, source revision, checkpoint revision, seed, batch size and
20-warmup policy. It ran the five-frame smoke test, independent optimization
ablations, and 100 frames for vanilla, dense-14, and every adaptive budget.

| route | ViT tokens/tile | LLM image tokens | wall mean ms | wall P50/P95 ms | peak alloc MiB | path ADE/FDE vs vanilla | speed ADE/FDE vs vanilla |
|---|---:|---:|---:|---:|---:|---:|---:|
| vanilla | 1024 | — | 2193.30 | 2080.51 / 3610.64 | 2073.80 | — | — |
| dense14 | 1024 | 512 | 2191.11 | 2083.79 / 3593.94 | 2073.81 | 0 / 0 | 0 / 0 |
| adaptive 1.00 | 1024 | 512 | 2346.29 | 2249.34 / 3791.12 | 2177.13 | .0020 / .0043 | .0188 / .0385 |
| adaptive .85 | 871 | 512 | 2287.73 | 2189.68 / 3649.44 | 2177.12 | .0944 / .1868 | 1.1157 / 2.4459 |
| adaptive .70 | 718 | 512 | 2277.88 | 2197.03 / 2992.27 | 2177.10 | .1557 / .3497 | 1.3330 / 2.7285 |
| adaptive .50 | 511 | 512 | 2229.71 | 2211.65 / 2821.80 | 2173.78 | .3705 / .8219 | 2.4180 / 5.1331 |
| adaptive .35 | 358 | 512 | 2314.37 | 2558.40 / 2784.11 | 2173.78 | .6408 / 1.2631 | 3.3371 / 7.1137 |

The refreshed run confirms lower pre-ViT tokens and lower visual-encoder cost,
but no LLM-token reduction and no overall latency win against the matched
vanilla control. The new stage records measure token gathering, sparse
projection adapter, pretrained MLP1, placeholder compaction and image-token
insertion. At rho=.35, representative per-tile GPU stages were: selection
39.64 ms, InternViT 27.04 ms, projection 55.69 ms, pretrained MLP1 .37 ms,
and sparse projection adapter .29 ms.

The independent five-frame ablation is in `optimization_ablation_5.json`; all
four single-optimization modes completed. Actual coordinate-based SVG overlays
for every adaptive budget are included in the results archive.

The refreshed archive is
`dist/DriveSPLIT-M2-optimized-v3-results.zip` with SHA-256
`b2757ae10c301182e88d11e668147834378033b9f8f9713dce8ddebb6d8479b3`.

## Interpretation and remaining limitation

Pre-ViT compression is real and measured, but LLM compression is not present:
the learned projection is absent and the structural adapter is untrained.
The results therefore validate the optimized execution path, not a trained
quality-preserving compressed model. A trained Patch28 adapter or a valid
representation that reduces downstream LLM image tokens is still required for
an end-to-end latency win beyond the visual encoder stage.
