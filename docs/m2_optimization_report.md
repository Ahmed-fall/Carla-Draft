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

## Correctness evidence

After the changes, the local full suite passed **572 tests**, with **31
skipped** and **32 warnings**. New tests compare optimized sparse positional
assembly and mixed 14/28 projection against the retained reference path.

## GPU results

The new Kaggle kernel is still the source of truth for post-optimization GPU
numbers. This section will be filled only from its downloaded result archive;
no improvement is inferred from static inspection or local CPU tests.
