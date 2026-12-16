# DriveSPLIT: Adaptive Pre-ViT Tokenization and Visual Grounding for Driving VLAs

Shared baseline repository for the 6-member **DriveSPLIT** project built on **SimLingo** (`InternVL2-1B` / `InternViT-300M` + `Qwen2-0.5B`) and **CARLA 0.9.15 + Bench2Drive**.

---

## 1. Repository Layout & Team Ownership

Each member owns a self-contained package with a frozen shared interface:

| Member | Ownership | Primary Directory / Files | Phase 0 Deliverable |
| :--- | :--- | :--- | :--- |
| **M1** | CARLA 0.9.15, Bench2Drive Splits, `LatencyInjectedAgent`, Closed-Loop Eval | `drivesplit/carla/`, `scripts/setup_carla_bench2drive.sh`, `scripts/prepare_route_splits.py`, `scripts/run_carla_eval.py`, `scripts/verify_latency_wrapper.py` | Vanilla SimLingo on Dev10 + verified 500 ms tick-delay wrapper |
| **M2** | Multi-Scale Patchifier & Pre-ViT SPLIT Integration | `drivesplit/vision/vanilla.py`, `drivesplit/vision/multiscale_patchifier.py` | Multi-scale patch embed stub + FlashAttention varlen packing |
| **M3** | Dynamic Budget Policy (PPO + Command-Aware Corridor) | `drivesplit/policy/` (`command_prior.py`, `conditioning.py`, `budget_policy.py`, `ppo_lagrangian.py`, `trainer.py`, `drivesplit_model.py`), `scripts/m3_*.py`, `docs/m3/` | Vision-only command/speed prior; budget-following `drivesplit` module |
| **M4** | Patch-Area Log-Bias & Matched-Budget Baselines (APT / LoFi / ToMe) | `drivesplit/calibration/area_log_bias.py`, `drivesplit/calibration/baselines.py` | APT & LoFi baseline stubs + `+log(k)` calibration |
| **M5** | Causal Interventions & Shortcut Audit | `drivesplit/causal/interventions.py` | Injection check (`ADE < 1e-3 m`) on vanilla SimLingo |
| **M6** | 10K Offline DataLoader, CUDA Profiler, Bootstrap CIs, Shared CSV | `drivesplit/profiling/`, `results/experiment_log.csv` | 10K DataLoader + CUDA-event profiler |

Shared contracts (jointly governed):
- `config.yaml` + `drivesplit/config.py` — Unified configuration & dot-notation CLI overrides.
- `drivesplit/interfaces.py` + `drivesplit/registry.py` — Integration Rule 1 shared PyTorch vision contract.
- `drivesplit/utils/experiment_logger.py` + `results/experiment_log.csv` — Integration Rule 3 shared CSV ledger.

---

## 2. Integration Rules (Mandatory)

1. **Shared Model Interface**: Every vision module (M2, M3, M4) MUST inherit `BaseVisionModule` and implement:
   ```python
   forward(images, ego_state, target_points, rho) -> (tokens, area_k, aux_timing)
   ```
   Swapping `vision.method` in `config.yaml` (`vanilla`, `split`, `drivesplit`, `apt`, `lofi`, `tome`) automatically swaps the model for Member 1 (CARLA) and Member 5 (Causal Harness) without touching evaluation code.
2. **Pinned Commits & Fixed Seeds**: Use fixed seeds `(42, 43, 44)` and record pinned upstream commits in `config.yaml`.
3. **Log Every Run**: Every GPU / CARLA run MUST log `run_id`, `git_commit`, `seed`, `rho`, `ADE/FDE` or `DS/SR`, and `ms/frame` into `results/experiment_log.csv` via `log_experiment_run(...)` before check-in discussion.

---

## 3. Quickstart

### Step 1: Set up the Python environment (All Members)
```bash
bash scripts/setup_env.sh
```

### Step 2: Run baseline verification tests
```bash
pytest -q
python3 scripts/verify_latency_wrapper.py --delay-ms 500 --speed-mps 15
python3 scripts/check_interface.py
```

### Step 3: Member 1 Workstation Setup (CARLA 0.9.15 + Bench2Drive + SimLingo)
```bash
bash scripts/setup_carla_bench2drive.sh
```
This clones `RenzKa/simlingo` and `Thinklab-SJTU/Bench2Drive` into `third_party/`, prints the exact commits to pin in `config.yaml`, and builds:
- `configs/routes/dev10.xml` (10-route debugging split)
- `configs/routes/stratified44.xml` (Stratified 44-route split: 1 route per hazard skill)

To test route split generation offline before cloning Bench2Drive:
```bash
python3 scripts/prepare_route_splits.py --synthetic --output-dir configs/routes --seed 42
```

### Step 4: Run Closed-Loop CARLA Evaluation (Member 1)
Inspect the exact commands first with `--dry-run`:
```bash
# Vanilla SimLingo on Dev10 (Standard synchronous mode, seed 42)
python3 scripts/run_carla_eval.py --split dev10 --method vanilla --rho 1.0 --eval-mode standard --seeds 42 --dry-run

# DriveSPLIT on Stratified 44-route split (Latency-Injected mode, 3 seeds)
python3 scripts/run_carla_eval.py --split stratified44 --method drivesplit --rho 0.50 --eval-mode latency_injected --seeds 42 43 44 --dry-run
```
Remove `--dry-run` once CARLA 0.9.15 (`./CarlaUE4.sh -RenderOffScreen -carla-rpc-port=2000`) is running on the workstation.

---

## 4. Phase Gates

- **Phase 0 (Setup & Profiling)**: CUDA events confirm `T_ViT` is a meaningful share of step time; Vanilla Dev10 DS/SR logged; Injection Check `ADE < 1e-3 m`; everyone uses M6's DataLoader.
- **Phase 1 (Offline Vision Core)**: Merge M2 + M3 + M4 into `drivesplit`; Offline ADE/FDE beats APT and LoFi at `rho=0.50`; budget error `< 3%`; M6 confirms real ms speedup; M1 500 ms synthetic delay wrapper verified.
- **Phase 2 (Closed-Loop & Causal)**: 3-seed Stratified 44-route CARLA runs finish; Latency-Injected DS improves over Vanilla; shortcut ratio stays bounded under compression; 95% paired bootstrap CIs computed.
- **Phase 3 (Writeup)**: 8-page IEEEtran paper (IEEE ITSC / IEEE IV) with reproducible table scripts.
