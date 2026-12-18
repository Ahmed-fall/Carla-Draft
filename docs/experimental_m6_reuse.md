# M6 infrastructure reuse for the M2 comparison

## Verified original notebook

- Kaggle notebook: `amr120230247/clara-10000-frame`
- Title: `Clara 10000 frame`
- URL: `https://www.kaggle.com/code/amr120230247/clara-10000-frame`
- Last successful status: `COMPLETE`
- Last run: `2026-12-17T05:58:16.100Z`
- GPU: `NvidiaTeslaT4`
- Dataset attached by the original notebook: `amr120230247/clara-10000`
- Completed baseline: `10,000` frames, seed `42`, FP16, batch size `1`, 20 warm-ups
- SimLingo source: `743b243afd6cf5ff51b9fa1f8cac86f22d569684`
- SimLingo checkpoint: `26c7c89e797d4e25bbf640013317af8da26a5454`

The downloaded original source and metadata are preserved in
`notebooks/experimental/clara-10000-frame-original.ipynb` and
`notebooks/experimental/kernel-metadata-clara-10000-frame.json`.

The successful output archive contains 10,000 prediction and profiling rows;
the log reaches `Measured 10000/10000 frames`, and its completed run records
`number_of_frames: 10000`.

## Attached data reuse

The large private dataset was discovered through the authenticated Kaggle API:

- Owner: `amr120230247`
- Title: `SimLingo data`
- Slug: `drivesplit-m6-simlingo-10k-shards`
- Version: `1`
- Files: three data archives, three commentary archives, the 10K manifest and
  `source_inventory.json`
- Compressed data archive sizes: 4,714,554,960; 6,295,131,157; and
  7,386,349,012 bytes, plus commentary archives

The reused notebook attaches both the original `clara-10000` manifest/labels
dataset and the `SimLingo data` shard dataset. Its extraction cell reads the
mounted `.bin` gzip/tar archives directly and extracts only the members named
by the existing 10K manifest. It has no Hugging Face download fallback.

## M2 comparison

`DriveSPLIT-M6-M2-Reuse-Kaggle.ipynb` keeps the original M6 bundle, loader,
adapter and CUDA profiler. It adds the source-only experimental package and
the pinned external hook, then runs:

1. five-frame vanilla, dense-14 and adaptive smoke inference;
2. the same seed-42 100-frame cohort with vanilla, dense-14 and adaptive rho
   values `1.00`, `0.85`, `0.70`, `0.50`, and `0.35`.

It records patchifier time, vision time, prefill time, decode time, total and
wall latency, FPS, allocated/reserved VRAM, ViT token counts, LLM image-token
counts, and path/speed waypoint ADE/FDE against the matched vanilla rows.

The 10K vanilla result is preserved as a prior artifact and is not rerun by
the comparison notebook.
