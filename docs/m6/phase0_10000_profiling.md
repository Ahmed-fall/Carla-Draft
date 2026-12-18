# DriveSPLIT Phase 0 GPU profile

The definitive Phase 0 vanilla baseline is the completed 10,000-frame run
`aefd3794eff84fd691876be91e36a90e`. The 100-frame run
`98ceb830e4ae41b7945b8237c17be0dd` remains a historical smoke-test pilot and
must not be used for primary baseline selection.

| Run | GPU | Frames | Vision (ms) | GPU total (ms) | Vision share | p50 (ms) | p95 (ms) | Wall FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| vanilla-simlingo (aefd3794) | Tesla T4 | 10000 | 179.901 | 2281.291 | 7.886 | 2187.319 | 3685.453 | 0.434 |

Vision share is mean InternViT forward CUDA-event latency divided by mean total CUDA-event latency.
The official greedy loop recomputes the prefix. The first language pass is prefill, subsequent greedy passes are decode, and the action language pass is recorded separately.
KV figures describe unique CUDA storage in one returned cache, maximized across passes and frames. Cache storage and reuse are distinct. Null means unavailable.
Wall FPS uses complete per-frame wall time including loading, preparation, transfer and serialization. Worker startup, warmup and model load are excluded.
CUDA events on the current stream can include launch gaps and upstream synchronization. Stage hooks and cache traversal add host overhead. Compare runs with the same instrumentation and server settings.
Peak memory is the maximum per-frame allocator reading after transfer, including model residency. Reserved memory can retain warmup allocations.
These data alone support no conclusion about DriveSPLIT speedups.

## Reproduce this run

The published result covers the 10,000-frame training-split manifest, with
target-waypoint prompts on one Tesla T4 in FP16/eager mode. The end-to-end
frame mean was 2,302.072 ms. The original Kaggle output ZIP contains the exact
manifest, per-frame profile, predictions and figures. Store it outside Git.
The supplied archive is `DriveSPLIT-M6-10000-results.zip` with SHA-256
`b3109521549872bb4fb28b71f2f671bce98609c307c76aaf45f8d5837c19405a`.

Shared source shards and the frame list are available to collaborators through
the private Kaggle dataset `amr120230247/drivesplit-m6-simlingo-10k-shards`.
The reproduction notebook is `notebooks/m6/DriveSPLIT-M6-10000.ipynb`.
Attach the small `DriveSPLIT-M6-10000-input.zip` from the original M6 handoff
for exact manifest and waypoint reference hashes.

The canonical log is `results/experiment_log.csv`. The existing team columns
remain first. GPU percentiles in the added fields are CUDA-event measurements.
Validate the ledger with `python scripts/validate_m6_baseline.py` before sharing
new runs.
The existing `ms_per_frame` column is end-to-end wall time. Reference waypoint
ADE/FDE against labels on 8,194 frames have distinct columns from the team's
action drift metrics. The upstream SimLingo revision is in `simlingo_commit`.
A team checkout revision was unavailable for the standalone Kaggle run.
