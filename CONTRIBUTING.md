# Contributing to DriveSPLIT

## Branching Workflow

Keep `main` always green and passing `pytest -q` and `python3 scripts/check_interface.py` locally (no CARLA required on laptops).

Each team member works on their own branch and opens a PR into `main` once their phase gate passes:
- Member 1: `m1/carla-latency`
- Member 2: `m2/patchifier-split`
- Member 3: `m3/ppo-command-prior`
- Member 4: `m4/command-audit-baselines`
- Member 5: `m5/causal-audit`
- Member 6: `m6/dataloader-profiler`

## Pre-PR Checklist

1. Vision modules (M2, M3, M4) preserve the exact vision-only signature (NO HD-map leakage):
   `forward(images, ego_state, command, rho) -> (tokens, area_k, aux_timing)`
2. `pytest -q` passes locally with zero errors (and zero CARLA imports required).
3. `python3 scripts/check_interface.py` passes (no shape mismatches, no NaNs).
4. Any new hyperparameter is added to `config.yaml` (no hardcoded paths or seeds).
5. Long GPU training, CUDA profiling, and CARLA runs are submitted via `scripts/workstation_queue.py` (never run concurrently on the shared workstation GPU).
6. Results are appended to `results/experiment_log.csv` using `log_experiment_run(...)`.
7. Never commit datasets, CARLA binaries, checkpoints, `.gpu_queue/`, or `configs/workstation.env`.

## Short Team Check-In Template (Integration Rule 3)

Every check-in covers **only three items**:
1. **Commit & Metric Delta**: `<short_sha>` — metric change logged in `results/experiment_log.csv`
2. **Interface Blockers**: any blocker on `forward(...)`, `config.yaml`, Checks A–C, or M6 DataLoader (or `None`)
3. **Next Target Metric**: concrete next milestone from the Phase table
