# Contributing to DriveSPLIT

## Branching Workflow

Keep `main` always green and passing `pytest -q` and `python3 scripts/check_interface.py`.

Each team member works on their own branch and opens a PR into `main` once their phase gate passes:
- Member 1: `m1/carla-latency`
- Member 2: `m2/patchifier-split`
- Member 3: `m3/ppo-corridor`
- Member 4: `m4/logbias-baselines`
- Member 5: `m5/causal-audit`
- Member 6: `m6/dataloader-profiler`

## Pre-PR Checklist

1. Vision modules (M2, M3, M4) preserve the exact signature:
   `forward(images, ego_state, target_points, rho) -> (tokens, area_k, aux_timing)`
2. `pytest -q` passes with zero errors.
3. `python3 scripts/check_interface.py` passes (no shape mismatches, no NaNs).
4. Any new hyperparameter is added to `config.yaml` (no hardcoded paths or seeds).
5. Results are appended to `results/experiment_log.csv` using `log_experiment_run(...)`.
6. Never commit datasets, CARLA binaries, or model checkpoints (`.gitignore` blocks them).

## Short Team Check-In Template (Integration Rule 2)

Every check-in covers **only three items**:
1. **Commit & Metric Delta**: `<short_sha>` — metric change logged in `results/experiment_log.csv`
2. **Interface Blockers**: any blocker on `forward(...)`, `config.yaml`, or M6 DataLoader (or `None`)
3. **Next Target Metric**: concrete next milestone from the Phase table
