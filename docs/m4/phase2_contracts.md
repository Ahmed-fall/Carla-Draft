# M4 Phase 2 integration contracts

| Contract | Status | Evidence and remaining input |
| --- | --- | --- |
| C1 · SimLingo token splice | Missing on `origin/main` | `drivesplit/policy/drivesplit_model.py` is the Phase 0 vision wrapper. The M3 tracking branch has exact-budget selection and `m5_split_mask` in `DriveSPLITVision.forward`. M2's tracking branch exposes an experimental sparse projection in `drivesplit/vision/sparse_projection_adapter.py`. The merged callable must return SimLingo-width image tokens, original-token areas and the split mask together. |
| C2 · Trained checkpoint | Missing | The tracked config exposes `vision.checkpoint_path`. The integrated checkpoint and its loader are needed to measure route-only and command-aware SPLIT. The dense SimLingo checkpoint verified in Phase 1 loads independently. |
| C3 · M1 attempt results | Differs | The M1 tracking branch's `drivesplit/carla/junction_suite.py` defines `JunctionTrialResult` with `distance_m`, `command`, `followed_command`, `no_infractions` and `route_completed`. Export the executed attempts with the measured starting `speed_mps`, `config` and `seed`. The M4 parser accepts those names or the agreed `start_distance_m` and `success` fields. A suite manifest supplies planned trials only. |

## M4 adapter handoff

Configure `vision.checkpoint_path` with the trained SPLIT weights and
`calibration.final.split_backend_factory` with the integrated team's Python
entry point in `module:function` form. The factory receives `base` (the
loaded SimLingo adapter), `cfg` and `checkpoint_path` as keyword arguments.
It returns a backend with two methods.

- `select_mask(tiles, *, speed, target_points, command, rho, frame_id, seed, salt)`
  returns a one-dimensional, tile-major Boolean array. Each entry corresponds
  to a 2 × 2 block in the dense LLM image-token grid. True merges the block.
  The selector receives `command=None` for route-only SPLIT. Use the supplied
  frame ID, seed and salt if selection is stochastic. Select the exact merge
  count closest to the requested budget.
- `encode(tiles, merge_mask)` applies the supplied mask to the normalized
  image tiles and returns `drivesplit.calibration.adapters.SplitEncoding`.
  Supply the projected tokens in SimLingo LLM order, areas in dense LLM-token
  units (1 or 4), and the number of tokens processed by the ViT. The M4 adapter
  applies Log-Bias to the LLM for the ablation.

The offline runner checks the trained backend at ρ = 1 before evaluating a
compressed variant. It compares route and speed waypoint drift against the
dense SimLingo reference using the configured injection threshold. The backend
supports fresh selection and encoding with a supplied mask so M5 can measure
mask-held and mask-free interventions.
