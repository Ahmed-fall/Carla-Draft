# DriveSPLIT: Adaptive Pre-ViT Tokenization and Visual Grounding for Driving VLAs

Shared baseline repository for the 6-member **DriveSPLIT** project built on **SimLingo** (`InternVL2-1B` / `InternViT-300M` + `Qwen2-0.5B`) and **CARLA 0.9.15 + Bench2Drive**.

> **Workstation-First Execution Policy (No CARLA Locally):**
> Local dev machines need **no CARLA installation at all** — daytime work happens locally with coding and short unit/synthetic tests (5–20 cached/synthetic frames). All CARLA 0.9.15 rollouts, PPO training, and CUDA profiling execute sequentially on the shared **24 GB+ GPU workstation** through the file-locked GPU queue (`scripts/workstation_queue.py`).

---

## 1. Repository Layout & Team Ownership

Each member owns a self-contained package behind one frozen vision interface:

| Member | Ownership | Primary Directory / Files | Phase 0 Deliverable |
| :--- | :--- | :--- | :--- |
| **M1** | CARLA 0.9.15 (workstation), Bench2Drive Splits, `LatencyInjectedAgent`, Scoped Junction Command-Switching Suite (`PSR`, `D50`), Workstation GPU Queue | `drivesplit/carla/`, `drivesplit/utils/gpu_queue.py`, `scripts/setup_carla_bench2drive.sh`, `scripts/prepare_route_splits.py`, `scripts/prepare_junction_suite.py`, `scripts/run_carla_eval.py`, `scripts/verify_latency_wrapper.py`, `scripts/workstation_queue.py`, `scripts/workstation_sync.sh` | Vanilla SimLingo on Dev10 + verified 500 ms tick-delay wrapper |
| **M2** | Multi-Scale Patchifier & Pre-ViT SPLIT Integration | `drivesplit/vision/vanilla.py`, `drivesplit/vision/multiscale_patchifier.py` | Multi-scale patch embed stub + FlashAttention varlen packing |
| **M3** | Dynamic Budget Policy (PPO + Vision-Only Command-Aware Prior — **no HD-map leakage**) | `drivesplit/policy/spatial_prior.py`, `drivesplit/policy/ppo_lagrangian.py`, `drivesplit/policy/drivesplit_model.py` | Vision-only command/speed prior stub |
| **M4** | Command Adherence Audit (Checks A–C, `CSI`, `CIS`, `D_feas`, Commitment Gap), Matched-Budget Baselines (`APT`/`LoFi`/`ToMe`), Controlled Patch-Area Log-Bias Ablation | `drivesplit/calibration/command_audit.py`, `drivesplit/calibration/baselines.py`, `drivesplit/calibration/area_log_bias.py` | Checks A–C + APT/LoFi stubs |
| **M5** | Causal Interventions (`CAM-blank`, `E-swap`, `CMD-swap`, `PARAPHRASE`, `SWAP`, `NEGATE`) & Shortcut Audit | `drivesplit/causal/interventions.py` | Injection check (`ADE < 1e-3 m`) on vanilla SimLingo |
| **M6** | Junction-Indexed 10K DataLoader, CUDA Profiler, Bootstrap CIs, Shared CSV (`CFR`/`PSR`/`D50`) | `drivesplit/profiling/`, `results/experiment_log.csv` | 10K DataLoader (junction-indexed) + CUDA profiler |

Shared contracts (jointly governed):
- `config.yaml` + `drivesplit/config.py` — Unified configuration & dot-notation CLI overrides.
- `drivesplit/interfaces.py` + `drivesplit/registry.py` — Integration Rule 1 shared PyTorch vision contract.
- `drivesplit/utils/gpu_queue.py` + `scripts/workstation_queue.py` — Integration Rule 2 sequential workstation GPU queue.
- `drivesplit/utils/experiment_logger.py` + `results/experiment_log.csv` — Integration Rule 4 shared CSV ledger.

---

## 2. Integration Rules (Mandatory)

1. **Shared Model Interface (Vision-Only, No HD-Map Leakage)**: Every vision module (M2, M3, M4) MUST inherit `BaseVisionModule` and implement:
   ```python
   forward(images, ego_state, command, rho) -> (tokens, area_k, aux_timing)
   ```
   Swapping `vision.method` in `config.yaml` (`vanilla`, `split`, `split_route_only`, `drivesplit`, `apt`, `lofi`, `tome`) automatically swaps the model for Member 1 (CARLA & Junction Suite) and Member 5 (Causal Harness) without touching evaluation code.
2. **Workstation GPU Queue**: Daytime slots are for coding and short unit tests (5–20 cached frames). Long PPO training runs, CUDA profiling sweeps, and multi-seed CARLA rollouts run sequentially in the shared queue (`scripts/workstation_queue.py`) so concurrent jobs never crash VRAM.
3. **Short Check-Ins**: Cover only three items: (a) latest commit hash and metric change from `results/experiment_log.csv`, (b) interface blockers, and (c) next target metric.
4. **Log Every Run**: Every GPU / CARLA run writes `run_id`, `git_commit`, `seed`, `rho`, `ADE/FDE` or `DS/SR/PSR`, and `ms/frame` into `results/experiment_log.csv` via `log_experiment_run(...)` before results are discussed.

---

## 3. Workflow: Local Dev (No CARLA) vs. Shared Workstation

### A. Local Machine (All 6 Members — No CARLA Needed)
Run unit tests, latency-wrapper verification, and interface checks directly on your laptop:
```bash
# Activate your local PyTorch env (or run `bash scripts/setup_env.sh --mode local`)
PYTHONPATH=. pytest -v
PYTHONPATH=. python3 scripts/verify_latency_wrapper.py --delay-ms 500 --speed-mps 15
PYTHONPATH=. python3 scripts/check_interface.py
PYTHONPATH=. python3 scripts/prepare_junction_suite.py
```

### B. Syncing & Submitting Jobs to the Shared Workstation
1. Copy `configs/workstation.env.example` to `configs/workstation.env` (gitignored) and set your workstation SSH host, user, repo path, and conda env.
2. Sync code and submit a queued GPU job from your laptop:
```bash
bash scripts/workstation_sync.sh M1 carla_eval -- \
  python3 scripts/run_carla_eval.py --split dev10 --method vanilla --rho 1.0 --eval-mode standard --seeds 42
```

### C. On the Shared 24 GB+ GPU Workstation (Member 1 Setup & Queue Worker)
Run once on the workstation to install dependencies, clone `RenzKa/simlingo` + `Thinklab-SJTU/Bench2Drive`, link CARLA 0.9.15, and generate `dev10.xml`, `stratified44.xml`, and `junction_suite.json`:
```bash
bash scripts/setup_env.sh --mode workstation
bash scripts/setup_carla_bench2drive.sh
python3 scripts/prepare_junction_suite.py
```
Then drain queued team jobs sequentially inside `tmux` on GPU 0:
```bash
python3 scripts/workstation_queue.py list
python3 scripts/workstation_queue.py drain --gpu 0
```

---

## 4. Phase Gates

- **Phase 0 (Setup & Profiling)**: CUDA events confirm `T_ViT` is a meaningful share of step time; Vanilla Dev10 DS/SR logged; Injection Check `ADE < 1e-3 m`; Member 4 Checks A–C verify navigation prompt mode (`eval_route_as`, `user_flag`, `hist_len=1`).
- **Phase 1 (Offline Vision Core)**: Merge M2 + M3 + M4 into `drivesplit`; Offline ADE/FDE and CSI beat APT and LoFi at `rho=0.50`; budget error `< 3%`; M6 confirms real ms speedup; M1 500 ms latency wrapper + scoped junction suite verified.
- **Phase 2 (Closed-Loop & Causal)**: Lock *Vanilla*, *Best Baseline*, *Route-Only SPLIT* (`split_route_only`), and *Command-Aware DriveSPLIT* (`drivesplit`) into the master table; 3 seeds finish on Stratified-44; Latency-Injected DS improves over Vanilla; PSR does not collapse under compression; shortcut ratio stays bounded; 95% paired bootstrap CIs computed.
- **Phase 3 (Writeup)**: 8-page IEEEtran paper (IEEE ITSC / IEEE IV) with reproducible table scripts.
