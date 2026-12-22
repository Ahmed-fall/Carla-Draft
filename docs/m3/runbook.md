# M3 workstation runbook (dynamic budget policy)

Every command runs from the repo root. Stage and hypothesis labels follow the team plan: M3 owns
Phase 0 item "vision-only command/speed prior" and Phase 1 item "dynamic command-aware PPO policy
(rho in [0.35, 0.85])".

## 0. Environment (once)

```bash
bash scripts/setup_env.sh                    # torch matching the workstation CUDA
pip install -r requirements-m5.txt           # SimLingo stack, as M5 (transformers 4.46.3, hydra, lightning)
git clone https://github.com/RenzKa/simlingo third_party/simlingo
git -C third_party/simlingo checkout 743b243afd6cf5ff51b9fa1f8cac86f22d569684
pytest -q && python scripts/check_interface.py     # must stay green
```

SimLingo checkpoint and frames are the same as M5's (`docs/m5/workstation_runbook.md`, steps 1-3):
`causal.phase0.checkpoint`, `data/simlingo_index/phase0_sample_1000.csv`, `data/m5_extracted/`.

## 1. CPU sanity (no GPU, ~15 min)

```bash
python -m drivesplit.policy.run_train --task synthetic --run-id m3_synth_check --no-log
python -m drivesplit.policy.run_eval  --task synthetic --run-id m3_synth_check --no-log
```

Expect the budget table to pass (< 0.03) and the policy to beat uniform / APT on the synthetic
scenes. Synthetic numbers check the mechanics only; never report them as driving results.

## 2. Hazard boxes for the evaluation frames

```bash
python scripts/m3_extract_boxes.py --csv data/simlingo_index/phase0_sample_1000.csv \
    --archives /path/to/simlingo/shards --out data/m5_extracted
python scripts/m3_visualize_prior.py --csv data/simlingo_index/phase0_sample_1000.csv \
    --data-root data/m5_extracted --n 12 --out results/m3_geometry_check.png
```

The sheet picks frames with pedestrians first, then small lights, one per route, across scenarios
(`--pick first` takes the first rows instead).

**Gate:** open `results/m3_geometry_check.png`. Pedestrian boxes (red) must sit on pedestrians, light
boxes (green, thick) on the light heads (the thin dark-green box is SimLingo's own pole box), and the
prior's road band (blue tint) on the road. If walkers are offset vertically, flip their anchor in
`hazards.CENTER_ANCHORED`; if heads fall outside the green band, adjust
`policy.hazards.light_head_ez`; record either in design.md D.8.

## 3. Timing run (decides how many frames / updates fit)

```bash
python -m drivesplit.policy.run_train --task simlingo --run-id m3_timing --updates 2 --no-log \
    policy.rollout_frames=16 policy.minibatch_size=16 policy.data.num_frames=50
```

The first pass caches each frame's dense SimLingo rollout (one greedy generation per frame), later
rewards are one teacher-forced forward each. The console prints, for updates 1 and 2 and every 10th,
the update's total seconds, the rollout seconds and seconds per frame; `history.jsonl` has
`seconds`, `rollout_seconds` and `update_seconds`. Size the run from update 2 (update 1 includes the
cache): `hours = total_updates * rollout_frames * s_per_frame / 3600`. (Runs before 2026-12-22 logged
only the PPO step as `seconds`, which cannot size a run.)

## 4. Training (3 seeds)

```bash
for s in 42 43 44; do
  python -m drivesplit.policy.run_train --task simlingo --run-id m3_ppo_s$s policy.seed=$s
done
```

Resumable: rerun the same command after an interruption. Outputs in `results/m3_ppo_s<seed>/`.
Defaults come from `config.yaml: policy` (dual mode, eta, clip chosen in
`docs/m3/verification/dual_tuning.md`; the raw JSON is regenerated with
`python scripts/m3_tune_dual.py --out docs/m3/verification/dual_tuning.json --updates 120` and is not tracked). For the final policy use
`policy.encoder=coarse28_mean` (SimLingo's own InternViT `E_c` tokens, DECISIONS D1 / FU-4).

## 5. Evaluation (held-out routes)

```bash
for s in 42 43 44; do
  python -m drivesplit.policy.run_eval --task simlingo --run-id m3_ppo_s$s --drift
done
```

`results/m3_ppo_s<seed>/eval_summary.md` holds the three M3 metrics with 95 % CIs:
budget control error (target < 0.03 at 0.7 / 0.5 / 0.35), small-hazard fine recall vs uniform and
APT (target: +8 points at rho = 0.5), waypoint ADE / FDE vs dense SimLingo per method. At rho = 0.5
it also has the D3b ablation rows `policy_exact_no_distance` / `prior_no_distance` (prior without the
"in N meter" distance, paired against `policy_exact`). One row per rho goes to
`results/experiment_log.csv`.

## 6. Hand-off to M5 (causal audit of the policy)

```python
from drivesplit.causal import run_grid
from drivesplit.policy.checkpoint import load_checkpoint
from drivesplit.policy.m5_bridge import m5_cell_adapter_factory

# pixel_stats encoder: no SimLingo weights needed. For policy.encoder=coarse28_mean pass
# simlingo_model=<loaded SimLingo DrivingModel> so the frozen patch embedding is rebuilt.
policy, _ = load_checkpoint("results/m3_ppo_s42/policy.pt", map_location="cuda")
run_grid.main(["causal.grid.grid_id=m3policy_s42", "causal.phase0.route_as=command"],
              cell_adapter_factory=m5_cell_adapter_factory(policy.cuda()))
```

The factory keeps vanilla cells and replaces the matched-rho random-split cells with the policy
(exact budget, `mask_free` = the policy re-decides on the intervened input). The grid's model label
stays `random_split`; use a `grid_id` starting with `m3policy` so rows are not mixed with M5's control.

## 7. Phase 1 merge (M2 + M3 + M4)

`vision.method=drivesplit` already wraps M2's `decision_head`; after merging `m2-patchifier`:
`tests/policy/test_token_assembly.py::test_equals_m2_selection_when_available` starts running and
must pass, and `patchifier.use_pretrained_sparse_encoder=true policy.decision_mode=exact` runs the
policy's tokens through M2's sparse InternViT path.

## 8. Pre-ViT backend for M4's final comparison (FU-3, issue #11)

```yaml
# config.yaml
vision:
  checkpoint_path: results/m3_ppo_s42/policy.pt         # trained with policy.encoder=coarse28_mean
calibration:
  final:
    split_backend_factory: "drivesplit.vision.previt_backend:build_backend"
```

M4's `run_m4` then builds `drivesplit`, `split_route_only` and `drivesplit+logbias` through
`DriveSplitAdapter`. `select_mask` works on its own; `encode` needs M2's
`drivesplit.vision.sparse_encoder.encode_previt`. Until that lands the dense gate fails with a
`NotImplementedError` naming it.
