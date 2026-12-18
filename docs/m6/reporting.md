# DriveSPLIT M6 integration handoff

The pinned 100-frame manifest is `data/index/m6/manifest_profile_100.csv` and the recorded vanilla prediction cache is
`data/index/m6/vanilla_profile_100.jsonl`. The baseline uses the published SimLingo checkpoint.
These files define the Phase 1 quick comparison cohort. For paper-wide claims, agree on a held-out cohort and
re-run every model on that cohort. Keep the existing run configuration, prediction record IDs, and model/checkpoint
versions together.

## M2, M3 and M4 offline exports

Keep the team's vision interface `forward(images, ego_state, nav, rho) -> (tokens, area_k, aux_timing)`.
Use the existing profiling wrapper at that boundary with the team’s NavInput v2. After running the full model, export one JSONL row per
frame with `run_id,sample_id,route_id,frame_id,route,speed_waypoints,active_visual_tokens`. An optional `CSI`
column can come from the M4 command audit using a shared definition. Route and speed arrays contain 20 and 10 xy
positions in ego-frame metres respectively, ordered identically to the baseline. A singleton leading batch axis
is allowed. Use the counted active mixed-resolution tokens at the budget boundary for `active_visual_tokens`.
Keep LLM context counts distinct when reporting them. HD-map fields in the manifest are for offline scoring.

Copy `offline_plan.example.json` within this directory and point it at those exports. Run:

```bash
python -m drivesplit.profiling.reporting.integration offline docs/m6/offline_plan.json results/integration/offline
```

The scorer checks exact, unique sample/route/frame pairing and reports path and speed ADE/FDE as drift from saved
vanilla. It reports target rho, mean measured rho and mean absolute budget error in percentage points.
Its 95% intervals resample routes and keep the paired frames together. Synthetic results belong in a different
directory from measured runs.

For matched timing, rerun vanilla and the candidate under the same hardware and profiling settings and add
a `timing` object to that candidate. Set `vanilla_frames` and `candidate_frames` to per-frame CSV or JSONL files
with the frame keys, `run_id`, `total_ms` and `wall_ms`. Optional columns are `patchifier_ms`,
`peak_allocated_vram_mb`, `peak_reserved_vram_mb` and `kv_cache_bytes`, using the existing profiler's units.
Set `vanilla_metadata` and `candidate_metadata` to objects with the same `gpu_name`, `hardware_id`,
`precision`, `attention_backend`, `batch_size`, `torch_version`, `cuda_build`, `decode_policy`,
`timing_protocol`, `warmup` and `manifest_sha256`. Use `hardware_id` for the same workstation or Kaggle
allocation. Use `timing_protocol` to identify preprocessing, instrumentation and measurement boundaries.
The Phase 0 Kaggle timings provide a baseline record. Match the runtime again before claiming a speedup.
The command exports paired wall/GPU intervals and generates matched-protocol Pareto plots from measured rows.

For hazard overlays, pass a JSONL file with `image_path` relative to the image root, `image_size` as
`[width,height]`, and `decisions` as a list of objects with `x,y,size,selected`. Use the exact splitter
input image or tile and transform coordinates before exporting if necessary. Size must be 14, 28 or 56 pixels.

```bash
python -m drivesplit.profiling.reporting.integration overlays actual_patches.jsonl /path/to/images results/integration/overlays
```

## M1 closed-loop results

Provide the official ordered route list as a text file with one ID per line and CSVs with one row per
`route_id,seed,evaluation_mode`. Export both `standard` and `latency_injected` for seeds 42, 43 and 44.
Export DS, SR, RC and IS at route level. Add PSR, D50, Dfeas, commitment gap, CFR and shortcut ratio only where
they are legitimately attributable to the matching row. Junction-suite or intervention exports with different
units of analysis should use matching junction or intervention IDs and the generic paired bootstrap separately.
The command checks coverage on all 44 routes before generating CIs. It reports observed matched-pair counts
for available metrics and clusters paired deltas by route.

```bash
python -m drivesplit.profiling.reporting.integration closed-loop routes44.txt vanilla.csv candidate.csv results/integration/closed_loop
```

Use the existing `drivesplit.utils.experiment_logger` when generating each actual run. The baseline CSV is preserved.
Keep run summaries, input manifests and figures with the shared Git branch once its URL is available.
