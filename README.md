# DriveSPLIT: Adaptive Pre-ViT Tokenization and Visual Grounding for Driving VLAs

**Look hard where it matters.** A driving vision-language-action model pays as much for empty sky as for a pedestrian.
DriveSPLIT spends its image patches on the road ahead, under a budget ρ, and then checks that the model still looks at
the road and still follows the command instead of leaning on easy cues such as its own speed.

Built on **SimLingo** (InternVL2-1B: InternViT-300M + Qwen2-0.5B) and the SimLingo dataset (CARLA 0.9.15). CSE 429
Computer Vision and Pattern Recognition, E-JUST, Fall 2026.

![The DriveSPLIT demo site: the landing page, with the token budget and the command changing](docs/assets/readme/screenshots/home.gif)

**Contents:** [How it works](#1-how-it-works) · [Results](#2-results) · [Demo site](#3-demo-site) ·
[Repository layout](#4-repository-layout) · [Getting started](#5-getting-started) · [Integration rules](#6-integration-rules) ·
[Status and limits](#7-status-and-limits) · [Reports and docs](#8-reports-and-docs)

---

## 1. How it works

```mermaid
flowchart LR
    CAM["Front camera<br/>1024 × 512"] --> CROP["Crop + tile<br/>2 tiles of 448 px"]
    NAV["Speed, command,<br/>target points"] --> POL
    subgraph DS["DriveSPLIT (what we add)"]
        POL["Budget policy<br/>PPO-Lagrangian"] --> SPL["Patch splitter<br/>14 px or 28 px per region"]
    end
    CROP --> SPL
    subgraph SL["SimLingo (frozen)"]
        VIT["InternViT-300M<br/>vision encoder"] --> LLM["Qwen2-0.5B<br/>language model"]
        PROMPT["Prompt<br/>speed + route as text"] --> LLM
    end
    SPL --> VIT
    NAV --> PROMPT
    LLM --> PLAN["Plan<br/>20 path points, 10 speed waypoints"]
    LLM --> TXT["Commentary<br/>one sentence"]
    subgraph AUD["Measured around it"]
        BASE["Baselines<br/>Random, APT, LoFi, ToMe"]
        CAUS["Causal audit<br/>14 interventions"]
        PROF["Profiler<br/>10,000 frames"]
    end
    PLAN -.-> CAUS
    PLAN -.-> BASE
    LLM -.-> PROF
```

1. **Crop and tile.** The bottom 153 rows (the car's bonnet) go; the rest becomes two 448 px tiles.
2. **Choose a budget.** A policy reads the command, the speed and the image and decides which regions keep detail.
   It is trained with PPO and a Lagrangian budget constraint; the vision and language models stay frozen.
3. **Split before the encoder.** Kept regions get 14 px patches, the rest are merged into 28 px patches, so the vision
   encoder has less to do. The number of kept patches follows ρ exactly.
4. **Plan, then audit.** SimLingo writes a sentence, a path and a speed plan. We change one input at a time (blank the
   camera, swap the speed, rewrite the commentary, …) and measure how far the plan moves.

## 2. Results

| What | Result | Source |
|---|---|---|
| Where the time goes | Vision encoder **7.9 %**, writing the commentary **82 %** of 2.28 s per frame | 10,000 frames, Tesla T4, FP16 |
| Splitting before the encoder | Encoder time **−82 %** at ρ = 0.35 (145.8 → 26.2 ms); whole frame not faster yet | 100 frames, T4 |
| Fewer tokens for the language model | **−38 to −41 %** time per frame at ρ = 0.35, path drift ≤ **0.20 m** | 20 junction frames, 24 GB GPU |
| Budget policy | **99.5 %** small-hazard recall at ρ = 0.35 (APT 50.4 %), budget error ≤ 1.6 % | synthetic scenes, seeds 42–44 |
| Shortcut audit | Shortcut ratio **0.07** for the path, **1.11** for the speed plan | 100 frames, vanilla SimLingo |

### Where one frame's time goes

![Latency breakdown](docs/assets/readme/latency_breakdown.png)

Every new word of the commentary rereads all 512 image tokens, so decoding dominates. The vision encoder is under 8 %.

### Splitting before the vision encoder

![Pre-ViT splitting: encoder time and whole-frame time](docs/assets/readme/pre_vit_split.png)

The encoder gets 5.6× faster at ρ = 0.35. The whole frame does not, because the language model still reads 512 image
tokens. Path drift grows with the cut (0.16 / 0.37 / 0.64 m at ρ = 0.70 / 0.50 / 0.35) since the adapter is untrained.

### Fewer image tokens for the language model

![Token-reduction baselines: path drift and time per frame](docs/assets/readme/baselines.png)

Cutting tokens after the encoder is what saves wall-clock time. LoFi and ToMe keep the path closest to vanilla; APT
does no better than merging at random on these 20 frames.

### The budget policy

![Budget policy recall on synthetic scenes](docs/assets/readme/budget_policy.png)

At every budget the learned policy keeps the small hazards that fixed rules drop, and it hits the requested budget.

### Does it look at the road, or repeat what it is told?

![Causal audit: how far the plan moves under each intervention](docs/assets/readme/causal_audit.png)

Blanking the camera moves the path 1.66 m, so SimLingo does steer by what it sees. Changing the speed number in the
prompt moves the speed plan 6.28 m, more than taking the camera away (5.64 m): the speed plan leans on the given speed.
The commentary explains the plan but barely causes it (swap, negate, delete all move the path ≤ 4 cm).

Every number above is logged in [`results/experiment_log.csv`](results/experiment_log.csv) or in the member docs below;
the README charts are drawn from [`demo/frontend/lib/data/measured.json`](demo/frontend/lib/data/measured.json) and
[`demo/frontend/lib/content.ts`](demo/frontend/lib/content.ts).

## 3. Demo site

An interactive site (Next.js + FastAPI) in [`demo/`](demo/). It runs without the API on a bundled copy of its
responses. Demo pages say "Simulated data" until a real precompute is loaded; the Results page shows measured numbers.

| | |
|---|---|
| ![Architecture on the landing page](docs/assets/readme/screenshots/home_architecture.png) **Landing page:** the whole system, interactive | ![Frame explorer](docs/assets/readme/screenshots/explore.png) **Explore:** 40 frames with filters |
| ![Frame viewer](docs/assets/readme/screenshots/frame.png) **Frame:** token blocks on the image, the plan, the budget | ![Method comparison](docs/assets/readme/screenshots/compare.png) **Compare:** two to four methods at one budget |
| ![Intervention lab](docs/assets/readme/screenshots/lab.png) **Lab:** one intervention, before and after | ![Results page](docs/assets/readme/screenshots/results.png) **Results:** the measured numbers, with tables |

```bash
# Bundled data, no backend: http://localhost:3000
cd demo/frontend && npm ci && npm run build && npm start

# App + API together: http://localhost:3000 and http://localhost:8000/docs
cd demo && DEMO_SEED_FAKE=1 docker compose up --build
```

Press **P** for presentation mode. More in [`demo/frontend/README.md`](demo/frontend/README.md),
[`demo/backend/README.md`](demo/backend/README.md) and the five-minute script
[`demo/frontend/DEMO_SCRIPT.md`](demo/frontend/DEMO_SCRIPT.md). Camera frames from the SimLingo dataset are never
committed: its licence does not allow it.

## 4. Repository layout

```mermaid
flowchart TB
    IF["drivesplit/interfaces.py + registry.py<br/>shared vision contract"]
    IF --> V["drivesplit/vision<br/>M2 · patch splitter"]
    IF --> P["drivesplit/policy<br/>M3 · budget policy"]
    IF --> C["drivesplit/calibration<br/>M4 · command audit, baselines"]
    V --> I["drivesplit/integration<br/>SimLingo runtime hooks"]
    P --> I
    C --> I
    I --> CA["drivesplit/causal<br/>M5 · interventions, shortcut audit"]
    I --> CL["drivesplit/carla<br/>M1 · latency wrapper, junction suite"]
    I --> PR["drivesplit/profiling<br/>M6 · data loader, profiler, bootstrap"]
    CA --> LOG[("results/experiment_log.csv")]
    CL --> LOG
    PR --> LOG
    C --> LOG
    LOG --> DEMO["demo/<br/>FastAPI + Next.js site"]
```

| Member | Work | Code |
|---|---|---|
| M1 · Ahmed Hassan Madi | Closed-loop CARLA, 500 ms latency wrapper, junction suite, workstation GPU queue | [`drivesplit/carla`](drivesplit/carla), `scripts/workstation_queue.py` |
| M2 · Mona Mohamed Awad | Multi-scale patchifier, splitting before the encoder | [`drivesplit/vision`](drivesplit/vision) |
| M3 · Moamen Ahmed Fouad | Budget policy (PPO-Lagrangian, map-free command prior), demo API | [`drivesplit/policy`](drivesplit/policy), [`demo/backend`](demo/backend) |
| M4 · Noureldin Atef Ragab | Command audit, matched-budget baselines (APT, LoFi, ToMe), demo site | [`drivesplit/calibration`](drivesplit/calibration), [`demo/frontend`](demo/frontend) |
| M5 · Yassin Mahmoud Alam Elden | Causal interventions and shortcut audit | [`drivesplit/causal`](drivesplit/causal) |
| M6 | 10,000-frame data path, CUDA stage profiler, bootstrap statistics | [`drivesplit/profiling`](drivesplit/profiling) |

Shared, jointly governed files:

- `config.yaml` + `drivesplit/config.py`: one configuration with dot-notation CLI overrides.
- `drivesplit/interfaces.py` + `drivesplit/registry.py`: the shared vision contract.
- `drivesplit/utils/gpu_queue.py` + `scripts/workstation_queue.py`: the sequential GPU queue.
- `drivesplit/utils/experiment_logger.py` + `results/experiment_log.csv`: the shared run ledger.

Other folders: `scripts/` (entry points per member), `tests/` (pytest; GPU tests are marked `gpu` and skipped by
default), `data/index/` (frame indexes; the dataset itself is never committed), `docs/` (design notes and reports).

## 5. Getting started

Local machines need no CARLA. Daytime work is code and short tests on 5–20 cached or synthetic frames; model runs,
PPO training, profiling and CARLA rollouts go through the queue on the shared 24 GB GPU workstation.

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                                   # 749 passed, 17 skipped (GPU tests) on main
python scripts/check_interface.py                     # contract + token budget of every module
python scripts/verify_latency_wrapper.py --delay-ms 500 --speed-mps 15
```

Use the project's virtual environment: `tests/` is a namespace package, so a stray global package named `tests` can
shadow it.

Submitting work to the workstation:

```bash
cp configs/workstation.env.example configs/workstation.env      # gitignored: host, user, repo path, conda env
bash scripts/workstation_sync.sh M1 carla_eval -- \
  python3 scripts/run_carla_eval.py --split dev10 --method vanilla --rho 1.0 --eval-mode standard --seeds 42
```

On the workstation (once, then drain the queue inside `tmux`):

```bash
bash scripts/setup_env.sh --mode workstation
bash scripts/setup_carla_bench2drive.sh
python3 scripts/workstation_queue.py drain --gpu 0
```

Member runbooks: [M3](docs/m3/runbook.md), [M4](docs/m4/runbook.md), [M5](docs/m5/workstation_runbook.md),
[M6](docs/m6/team-integration.md).

## 6. Integration rules

1. **One vision interface.** Every vision module inherits `BaseVisionModule` and implements
   `forward(images, ego_state, nav: NavInput, rho) -> (tokens, area_k, aux_timing)`. Build `nav` with
   `NavInput.build(target_points, command, route_as=...)`. Changing `vision.method` in `config.yaml` (`vanilla`,
   `split`, `drivesplit`, `apt`, `lofi`, `tome`) swaps the model without touching evaluation code.
2. **One GPU queue.** Long jobs run one at a time through `scripts/workstation_queue.py`, so they never fight for VRAM.
3. **Log every run.** Every GPU or CARLA run writes its `run_id`, commit, seed, ρ, metrics and ms/frame to
   `results/experiment_log.csv` via `log_experiment_run(...)` before anyone discusses it.
4. **Same frames, same seeds.** Methods are compared on the same frames and budgets, with seeds 42, 43, 44 and greedy
   decoding. Times from different GPUs are never compared.

Design decisions are recorded in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## 7. Status and limits

- **Done and measured:** stage profile on 10,000 frames; pre-encoder splitting; four token-reduction baselines at
  three budgets; the budget policy on synthetic scenes; the causal audit on vanilla SimLingo; the demo site.
- **Splitting before the encoder** makes the encoder 5.6× faster but not the whole frame, because the language model
  still reads 512 image tokens. Joining the split with the token cut after the encoder is the open step.
- **The budget policy** is trained on synthetic scenes only; the demo marks it "Not trained yet" on SimLingo frames.
- **Command following** cannot be ranked between methods yet: 20 junction frames give intervals that are too wide.

## 8. Reports and docs

- Final report (PDF): [`docs/report/drivesplit_final_report.pdf`](docs/report/drivesplit_final_report.pdf)
- Project plan: [`docs/plan/DriveSPLIT_plan.pdf`](docs/plan/DriveSPLIT_plan.pdf)
- Patch splitter: [`docs/m2_optimization_report.md`](docs/m2_optimization_report.md),
  [`docs/experimental_m6_m2_results.md`](docs/experimental_m6_m2_results.md)
- Budget policy: [`docs/m3/design.md`](docs/m3/design.md)
- Command audit and baselines: [`docs/m4/design.md`](docs/m4/design.md), [`docs/m4/reproduce.md`](docs/m4/reproduce.md)
- Causal audit: [`docs/m5/metrics.md`](docs/m5/metrics.md)
- Profiling and data: [`docs/m6/phase0_10000_profiling.md`](docs/m6/phase0_10000_profiling.md),
  [`docs/m6/reporting.md`](docs/m6/reporting.md)

---

CSE 429 Computer Vision and Pattern Recognition, Egypt-Japan University of Science and Technology (E-JUST).
Instructor: Dr. Ahmed Gomaa. The SimLingo dataset and model are by their authors; see their licence before reusing frames.
