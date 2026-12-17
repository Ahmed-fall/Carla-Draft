# M5 workstation runbook (RTX 4070 Ti, 12 GB)

Run these from the Carla-Draft repo root, on an up-to-date `main`. Phase 0 runs in fp32; Phase 1 and
the grid run in bf16 (docs/DECISIONS.md D8). Do not run them next to CARLA or a training job.

## 1. Environment (once)
```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121   # match the CUDA version
pip install -r requirements-m5.txt
git clone https://github.com/RenzKa/simlingo third_party/simlingo
git -C third_party/simlingo checkout 743b243afd6cf5ff51b9fa1f8cac86f22d569684
```

## 2. Model weights (once, about 4–5 GB; put the HF cache on a large disk)
```bash
export HF_HOME=/path/with/space/hf
huggingface-cli download RenzKa/simlingo --local-dir checkpoints/simlingo
huggingface-cli download OpenGVLab/InternVL2-1B --revision 0d75ccd166b1d0b79446ae6c5d1a4a667f1e6187 \
  --local-dir pretrained/InternVL2-1B
find checkpoints/simlingo -name "*.pt" -o -name config.yaml   # locate the state dict and .hydra/config.yaml
```
`causal.phase0.hydra_config` defaults to the agent's rule (`<ckpt>/../../../.hydra/config.yaml`). Override it if the download layout differs.

## 3. Phase-0 frames (only the 1,000 sampled frames; the archives are read-only)
```bash
python scripts/m5_extract_frames.py \
  --csv <datasets>/simlingo_index/phase0_sample_1000.csv \
  --archives <datasets> --out <outside-datasets>/m5_extracted
```

## 3b. Pre-flight (before every long run)
```bash
python scripts/m5_preflight.py      # packages, GPU, no flash-attn, SimLingo and InternVL2 pins, checkpoint, frames, templates, disk
```
It prints OK/WARN/FAIL per check and exits 1 if anything fails. Do not install `flash-attn`: with it
InternVL leaves the eager attention path (D8).

## 4. Tests, then runs
```bash
export SIMLINGO_CKPT_FILE=checkpoints/simlingo/<...>/pytorch_model.pt
export M5_SAMPLE_CSV=<datasets>/simlingo_index/phase0_sample_1000.csv
export M5_DATA_ROOT=<outside-datasets>/m5_extracted
pytest -q tests/causal                                         # CPU tests
M5_RUN_GPU=1 pytest -q -s tests/causal/test_injection_check.py   # real model, 5 frames

python -m drivesplit.causal.run_audit causal.phase0.num_frames=5      # smoke test
python -m drivesplit.causal.run_audit                                 # 1,000 frames, fp32, seed 42
python -m drivesplit.causal.run_audit causal.phase0.dtype=bf16 causal.phase0.num_frames=50
```
Each run writes `results/<run_id>/frames.parquet` and appends one row to `results/experiment_log.csv`. The exit code is 0 if the gate passes and 2 if it fails.

Send back: the printed JSON summary of each run, the `frames.parquet` files, and the new CSV rows.

Navigation prompt: `causal.phase0.route_as` is `command` (decided, metrics.md C.11), so Phase 0
checks the injection in command mode (the plan's Phase-0 pass condition (d)). For a comparison with
SimLingo's evaluation default, add a target-point run: `causal.phase0.route_as=target_point
causal.phase0.num_frames=200`.

## 5. Phase 1 (offline interventions; only after the Phase-0 gate passes)
```bash
python -m drivesplit.causal.run_phase1 causal.phase1.num_frames=5     # smoke test, all unblocked ops
python -m drivesplit.causal.run_phase1 causal.phase1.num_frames=100   # timing check before the full run
python -m drivesplit.causal.run_phase1                                # 1,000 frames, bf16, seed 42
```
Per frame this runs 9 generations (clean, CAM_BLANK, the speed swap, CMD_SWAP, 5 corruptions) and 8
teacher-forced passes (SELF, PARAPHRASE, NEGATE, SWAP, DELETE, CAM_BLANK, the speed swap, CMD_SWAP).
ES_SWAP_TP is logged as skipped in command mode (D6a). Generation has no KV cache, so check
the per-frame time on the 100-frame run before starting the 1,000-frame run. Subsets:
`causal.phase1.ops=SELF,NEGATE,DELETE,CAM_BLANK`.

Each run writes `results/<run_id>/frames.parquet`, `results/<run_id>/summary.json` and one
row to `results/experiment_log.csv` (headline ratios, CAM_BLANK regen denominator).

Phase 1 saves rows every 25 frames (`causal.phase1.flush_every`). If a run stops, rerun the same
command with `causal.phase1.run_id=<run_id printed at the start>`: saved frames are skipped. The
run refuses to resume if the settings or git commit changed.

Decided settings are the config defaults (metrics.md C.1, C.2): `donor_rule=same_shard_other_route`
(SWAP and ES_SWAP_SPEED on; ES_SWAP_TP only in target-point mode) and follow-through `simlingo_end` + `floor`.
Smoke test on the real model first: `M5_RUN_GPU=1 pytest -q -s tests/causal/test_phase1_gpu.py`.

Tables and figures for a run (written to `results/<run_id>/report/`):
```bash
python scripts/m5_phase1_report.py results/<run_id>
```

Send back: the `report/` folder, `summary.json`, `frames.parquet` and the new CSV row of each run.

## 6. Phase-1 grid (models × ρ × condition × mask mode × seed)
Settings are in `causal.grid` (keys it leaves out come from `causal.phase1`, then `causal.phase0`).
Defaults: vanilla and the random-split stub, ρ ∈ {0.7, 0.5, 0.35}, conditions clean, NOISE_30,
NOISE_50, FOG_0.3, FOG_0.7, DARK, mask modes held and free, seeds 42/43/44, 200 frames. Vanilla runs
once per seed at ρ = 1 with mask mode `none`. The model is loaded once.
```bash
M5_RUN_GPU=1 pytest -q -s tests/causal/test_phase1_gpu.py                    # incl. random split on the real model
python -m drivesplit.causal.run_grid causal.grid.grid_id=smoke causal.grid.num_frames=2 causal.grid.seeds=42
python -m drivesplit.causal.run_grid causal.grid.grid_id=g200                 # the full grid
python scripts/m5_grid_report.py results/g200
```
Workload per frame, condition and mask mode: 4 generations and 8 teacher-forced passes (the
phase-1 ops without the corruptions, which are the condition axis here). A random-split cell runs
6 conditions × 2 mask modes = 12 of these per frame, a vanilla cell 6. The full default grid is 9
random-split cells and 3 vanilla cells, 25,200 frame × condition × mask units: time the smoke grid
first, then cut seeds, conditions or `num_frames` if needed (e.g. `causal.grid.seeds=42`).

Output: `results/<grid_id>/<cell_id>/{frames.parquet, summary.json}` per cell (one summary per
condition/mask mode), `results/<grid_id>/grid_summary.csv` (long format) and one
`experiment_log.csv` row per cell × condition × mask mode (`rho` = target, `budget_error` =
realised − target). Rerun with the same `grid_id` to resume: finished cells are skipped and
the unfinished one resumes from its saved frames. Send back the whole `results/<grid_id>/` folder.

