<div align="center">

# 🚗 DriveSPLIT Demo API

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-SQLModel-003B57?logo=sqlite&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-precompute%20only-EE4C2C?logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
[![demo CI](https://github.com/Ahmed-fall/Carla-Draft/actions/workflows/demo.yml/badge.svg)](https://github.com/Ahmed-fall/Carla-Draft/actions/workflows/demo.yml)
![Contract](https://img.shields.io/badge/API%20contract-v1-blueviolet)
![Version](https://img.shields.io/badge/version-1.0.0-informational)

> **The backend of the DriveSPLIT web demo: precomputed SimLingo results from our real model code, served from one SQLite file. Offline, on a laptop, no GPU.**

</div>

---

## 📖 Overview

A viewer of the demo picks a real driving frame from our SimLingo dataset sample and sees what
SimLingo says and does, which image regions each method keeps at a budget ρ, how that changes under
compression (vanilla vs random split vs APT / LoFi / ToMe vs DriveSPLIT) and under M5's causal
interventions, plus our headline numbers.

SimLingo needs a GPU and about 2.3 s per frame, so the demo runs in **replay mode**: `precompute.py`
runs the real adapters once on the workstation and writes everything into `demo.db`; the API serves
that file in a few milliseconds. Live inference for one frame is optional (`DEMO_MODE=live`).

The `demo.db` we ship is built **without a new GPU run**: `import_handoff.py` reads the results the
workstation already produced on 2026-12-22 (M4's smoke audit, M5's Phase-1 vanilla run and M6's
profile, the `drivesplit_handoff` folder) and writes them through the same models. What it holds and
what those runs did not record is listed under [What the shipped demo.db holds](#-what-the-shipped-demodb-holds).

This folder is issue **#19** (owner: Moamen). The app is #20 (Nour Atef), the frames, images, overlays
and metric imports are #21 (Mona).

---

## 🚀 Features

### 🔌 API contract v1
- Every endpoint of the frozen contract, Pydantic models field for field (`app/schemas.py`)
- One example response per endpoint in [`contract/`](contract/), the files the app mocks against
- OpenAPI at **`/docs`**; errors are always `{"error", "detail"}` with the right HTTP status

### 🗄️ One SQLite file
- SQLModel schema shared with Mona's import script (`app/models.py`): `frames`, `methods`,
  `predictions`, `interventions`, `metrics`, `profile`, `overlays`, `runs`
- Index on `(frame_id, method, rho)`; WAL mode, so the API reads while precompute writes
- **Every number traces to a `runs` row** with its `git_commit`, source and parameters

### 🧪 Real model code, no re-implementation
- Predictions through M5's `SimLingoAdapter` (vanilla) and M4's `build_m4_adapter`
  (random split, APT, LoFi, ToMe, DriveSPLIT)
- Interventions through M5's `run_phase1_frame`; the action of each intervention is recorded from
  the very rollout that produced it and checked against M5's own drift numbers
- Command navigation, greedy decoding, seed 42, bf16 (DECISIONS D8); resumable

### 🛰️ Ready for the presentation room
- Works with no internet: static images with long `Cache-Control`, ETags and `304`s
- CORS for the app and the Framer site; gzip on large responses
- p95 latency **~6 ms** over HTTP on the 40-frame database (acceptance: < 200 ms)
- `seed_fake.py`: a deterministic fake database, so the app and CI never wait for a GPU

---

## 🏗️ Architecture

```
 Framer site ──"Open the demo"──► Next.js app (#20) ──REST/JSON──► FastAPI  (this folder)
                                                                   ├─ SQLite   demo/data/demo.db
                                                                   ├─ /static  demo/data/static/
                                                                   └─ /api/infer  (DEMO_MODE=live, GPU)

 GPU workstation                                                  laptop / Docker
 ────────────────                                                 ───────────────
 frames.csv (#21) ─► precompute.py ─► demo.db ──(release asset)──► docker compose up
                      ├─ SimLingoAdapter      (M5)  vanilla
                      ├─ build_m4_adapter     (M4)  random_split · apt · lofi · tome · drivesplit
                      └─ run_phase1_frame     (M5)  CAM_BLANK · NEGATE · PARAPHRASE · DELETE ·
                                                    ES_SWAP_SPEED · CMD_SWAP · DARK · FOG_0.7
```

### 🧰 Tech Stack

| Technology | Purpose |
|---|---|
| FastAPI + Uvicorn | REST API, OpenAPI docs, static files |
| Pydantic v2 | Response models = API contract v1 |
| SQLModel / SQLAlchemy | Schema and queries over one SQLite file |
| PyTorch + SimLingo (precompute only) | Real predictions and interventions on the workstation |
| Docker Compose | One-command start, offline |
| GitHub Actions | Ruff, pytest, image build and smoke test |

---

## 🛠️ Installation and Setup

### 1. Run the API on the fake database (any laptop, 1 minute)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r demo/backend/requirements-dev.txt
python demo/backend/seed_fake.py --out demo/data/demo.db --images   # 40 fake frames + placeholder images
cd demo/backend
uvicorn app.main:create_app --factory --port 8000                   # http://localhost:8000/docs
```

### 2. Build the real database from the workstation hand-off (no GPU, what we ship)

Download the `drivesplit_handoff` folder from the team Drive (it holds `m4_smoke/`,
`m5_phase1_vanilla_bf16_s42_*/` and `experiment_log.csv`), then:

```bash
pip install -r demo/backend/requirements-dev.txt                 # adds pandas + pyarrow for the parquet files
python demo/backend/import_handoff.py --handoff ~/Downloads/drivesplit_handoff --out demo/data/demo.db
# wrote demo/data/demo.db: {'frames': 20, 'predictions': 260, 'interventions': 1040, 'metrics': 13}
```

The frames come from `data/index/m6/m6_junction_20.csv` (in the repo). Each prediction's drift is
recomputed from the stored paths and the import stops if it disagrees with M4's own number by more
than 1 mm. Running it again gives the same rows.

### 3. Refill with images and commentary (GPU workstation, later)

Needs the full environment of the repository (`requirements.txt`, SimLingo checkpoint, the 40
extracted frames from #21 in `demo/data/frames/`).

```bash
# time 2 frames first
python demo/backend/precompute.py --frames demo/assets/frames.csv --out demo/data/demo.db --limit 2

# then the full job through the shared GPU queue (40 frames x 13 settings + interventions)
python3 scripts/workstation_queue.py submit --member M3 --type other --notes "demo precompute" -- \
    python demo/backend/precompute.py --frames demo/assets/frames.csv --out demo/data/demo.db --run-id demo_v1

# acceptance check: rerun vanilla on 3 stored frames, path ADE must stay < 0.03 m (metrics.md C.12)
python demo/backend/precompute.py --frames demo/assets/frames.csv --out demo/data/demo.db --verify 3
```

| Flag | Default | Meaning |
|---|---|---|
| `--methods` | `vanilla,random_split,apt,lofi,tome` | add `drivesplit` once FU-3 is configured |
| `--rhos` | `0.7,0.5,0.35` | budgets (vanilla always runs at 1.0, first) |
| `--interventions-for` | `vanilla` | methods whose interventions are stored; `all` or `none` |
| `--ops` | the 8 demo ops | M5 op names |
| `--run-id` | `demo_precompute_<time>` | rerun with the same id to resume; refuses a different commit |
| `--data-root` | `demo/data/frames` | where #21 extracted the frames |
| `--verify N` | off | rerun vanilla on N frames and compare |
| `key=value` | | config overrides, e.g. `vision.checkpoint_path=...` |

**DriveSPLIT rows.** After FU-3 (#11) set `vision.checkpoint_path` and
`calibration.final.split_backend_factory: "drivesplit.vision.previt_backend:build_backend"`, then run
the same command with `--methods vanilla,drivesplit --interventions-for drivesplit`. Existing rows are
skipped; `drivesplit` turns `available: true` and the app shows it with no UI change.

### 4. Start everything with Docker (offline)

```bash
cd demo
docker compose up --build                     # API on :8000, reads ./data/demo.db
DEMO_SEED_FAKE=1 docker compose up            # no demo.db yet: start on the fake database
docker compose --profile app up               # + the Next.js app on :3000 once #20 adds demo/frontend/
```

### ⚙️ Environment

| Variable | Default | Meaning |
|---|---|---|
| `DEMO_DB` | `demo/data/demo.db` | database file |
| `DEMO_STATIC_DIR` | `demo/data/static` | images served at `/static` |
| `DEMO_MODE` | `replay` | `live` enables `POST /api/infer` (GPU machine) |
| `DEMO_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | app origins |
| `DEMO_CORS_ORIGIN_REGEX` | `*.framer.app / .website / .ai / .com` | Framer site |
| `DEMO_STATIC_MAX_AGE` | `2592000` | `Cache-Control` max-age of `/static` |
| `DEMO_LIVE_TIMEOUT_S` | `60` | live job timeout |
| `DEMO_FRAMES_CSV`, `DEMO_DATA_ROOT`, `DEMO_DTYPE` | as precompute | live mode only |

### 📦 What the shipped demo.db holds

| Table | Rows | Source (all bf16, seed 42, commit `81b3ff2` unless noted) |
|---|---|---|
| `frames` | 20 junction frames | M6 junction index; `label` is M6's `hazard_type` |
| `predictions` | 20 frames x 13 settings | M4 smoke audit: vanilla at ρ 1 and random split / APT / LoFi / ToMe at ρ 0.70 / 0.50 / 0.35; path, speed waypoints, LLM tokens, realised ρ, ms per frame, drift vs vanilla |
| `interventions` | 1040 | M4's command swaps: each frame with the two other junction commands, held and regenerated commentary (`CMD_SWAP_<command>`), drift vs vanilla's own-command action |
| `metrics` | 13 | ADE / FDE vs vanilla from M4 (random split: mean of seeds 42, 43, 44); vanilla's SR_speed 0.070, CIS 0.112 and ρ_NEGATE 0.0020 with 95 % CIs from M5's Phase-1 run on 100 frames |
| `profile` | 1 | M6 stage profile, 10,000 frames on a T4 (fp16): ViT 179.9 ms, prefill 92.3 ms, decode 1875.3 ms, total 2302.1 ms per frame |
| `runs` | 4 | `m4_smoke`, the M5 run, M6's run `aefd3794`, and the import itself with the checkout's commit |

**Not recorded by those runs, so empty or null in this database:** the commentary text of every
prediction (`""`), the merge mask of the compressed methods (`null`; vanilla's is all `false`), target
points and route points (`[]`), GT commentary (`""`), and the path of each command swap (M4 keeps only
its drift). `drivesplit` stays `available: false` until FU-3 has a run. Images follow the
`/static/frames/<id>/` convention and appear once #21's extraction lands in `demo/data/static/`.

**Reproducibility** (acceptance item *same frame, same output*) is covered by the runs themselves:
M4's attention replay matched on every frame (`n_attention_replay_mismatches = 0` at
`replay_ade_m = 1e-6`, 34 cells) and M5's four injection checks (5 to 1000 frames, bf16 and fp32)
logged `injection_ade = 0` in `experiment_log.csv`. `precompute.py
--verify` stays available for the next GPU run.

---

## 🔌 API Reference

Interactive docs at **`/docs`**. Shapes: [`contract/`](contract/). Conventions: ego frame x forward,
y right, metres; `path` 20 points 1 m apart; `speed_wps` 10 points 0.25 s apart; `merged_mask` 128
blocks, tile-major, `true` = merged (DECISIONS D1), `null` for LoFi / ToMe (no 2×2 block merge).

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | `{status, version, mode}` |
| `GET` | `/api/frames?command=&scenario=&label=&q=` | frame list; `q` searches id, scenario, route and commentary |
| `GET` | `/api/frames/{id}` | one frame: image and tile URLs, ego state, route, GT commentary |
| `GET` | `/api/methods` | methods with family, budgets and `available` ("coming soon" when false) |
| `GET` | `/api/frames/{id}/predictions?method=&rho=` | commentary, path, speed waypoints, mask, tokens, drift vs vanilla |
| `GET` | `/api/frames/{id}/interventions?method=&rho=` | M5 interventions: what changed and what SimLingo did |
| `GET` | `/api/metrics?group_by=method,rho` | headline numbers; `status: pending` until a run exists |
| `GET` | `/api/profile` | M6 stage timings |
| `GET` | `/api/overlays?rho=` | M2 patch-selection overlays (#21) |
| `POST` | `/api/infer` | live mode: `{frame_id, method, rho}` → `202 {job_id}`; `409` while busy |
| `GET` | `/api/jobs/{id}` | live mode: `queued / running / done / error / timeout` + prediction |

```bash
curl "http://localhost:8000/api/frames/Accident--Town12_Rep0_1000_route0--0000/predictions?method=apt&rho=0.5"
```

```json
{
  "commentary": "Maintain the current speed.",
  "path": [[0.9982, -0.0597], [1.9911, -0.1789], "... 20 points"],
  "speed_wps": [[2.2793, -0.3154], "... 10 points"],
  "merged_mask": [true, false, "... 128 blocks"],
  "n_tokens_llm": 257, "n_tokens_vit": 2050, "rho_realized": 0.502, "ms_per_frame": 1764.46,
  "drift_vs_vanilla": {"ade_p": 0.0183, "fde_p": 0.0492, "ade_w": 0.2324, "fde_w": 0.4154},
  "source": "seed_fake"
}
```

**Frame ids** are URL-safe slugs of the dataset frame id (`app.models.frame_slug`:
`Accident/Town12_Rep0_1000_route0/0000` → `Accident--Town12_Rep0_1000_route0--0000`). Static files live at
`/static/frames/<id>/{camera.jpg, tile0.png, tile1.png, thumb.jpg}` (`app.models.static_urls`).

### For the import script (#21)

Write through `app.models` so the shapes stay right: create a `Run(run_id, git_commit, source="import:<file>")`
first, then `Frame` rows with `frame_slug(...)` ids and `static_urls(...)`, `Metric` rows (`status="pending"`
and `source_run=None` when the run does not exist yet), `Profile` and `Overlay` rows pointing at that run.
Store every ρ with `norm_rho()` (2 decimals). Rows the precompute already inserted for a frame are
minimal (no `route_points`); the import may update them.

---

## 🔁 Reproduce

```bash
pip install -r demo/backend/requirements-dev.txt
pytest -q demo/backend/tests       # contract, API, latency, seed_fake (+ precompute in the full env)
ruff check demo/backend
```

| Check | Where |
|---|---|
| Every response validates against the Pydantic model **and** matches `contract/*.json` | `tests/test_demo_contract.py` |
| Errors, filters, CORS (app + Framer), gzip, ETag / 304, live jobs, p95 < 200 ms | `tests/test_demo_api.py` |
| Same seed → same rows; every row traces to a `runs` row; budgets equal `drivesplit.budget` | `tests/test_demo_seed_fake.py` |
| Hand-off import: counts, same rows on rerun, runs, numbers, served within the contract, refuses drift that disagrees with M4 | `tests/test_demo_import_handoff.py` |
| Precompute on M5's tiny SimLingo: all methods, interventions, resume, `--verify`, DriveSPLIT via config | `tests/test_demo_precompute.py` |

---

## 📁 Project Structure

```
demo/
├── docker-compose.yml        backend (+ frontend under the "app" profile)
├── data/                     gitignored: demo.db, static/ (release asset)
└── backend/
    ├── app/
    │   ├── main.py           FastAPI app factory, endpoints, errors, CORS, gzip, static
    │   ├── schemas.py        Pydantic models = API contract v1
    │   ├── models.py         SQLModel schema (shared with #21's import), frame_slug, static_urls
    │   ├── db.py             engine (WAL), init, method availability
    │   ├── live.py           single-worker job queue for DEMO_MODE=live
    │   └── settings.py       environment variables
    ├── contract/             one example JSON per endpoint (the app mocks these)
    ├── import_handoff.py     the 2026-12-22 workstation hand-off -> demo.db (no GPU, what we ship)
    ├── precompute.py         real SimLingo results -> demo.db (GPU, resumable)
    ├── seed_fake.py          deterministic fake demo.db (no GPU)
    ├── tests/                contract, API, seed_fake, import, precompute
    ├── Dockerfile            replay-mode image (CPU, offline)
    └── requirements*.txt
```

---

## 🌍 Hosting and the data licence

The SimLingo dataset is released under the **SimLingo Dataset Licence Agreement for Non-Commercial
Use** (Wayve Technologies Ltd, January 2025; [dataset card](https://huggingface.co/datasets/RenzKa/simlingo),
[licence file](https://huggingface.co/datasets/RenzKa/simlingo/blob/main/LICENSE)). It allows academic
and teaching use, requires the credit *"This work was made using the SimLingo dataset, provided by
Wayve Technologies Ltd"* with a link to the licence on any derivative work, and does not grant
redistribution of the data itself.

**Decision:** the demo with camera frames runs **locally** (laptop or Docker, the presentation case);
only the Framer site is public. Before any public deploy (HF Spaces Docker / Render), get written
confirmation from the team that the frames may be shown publicly, and show the credit line in the
app footer.

---

## ⚠️ Limitations

- The shipped `demo.db` comes from the 2026-12-22 hand-off: 20 junction frames, no commentary text,
  no merge masks for the compressed methods, no target points (see the table above). A run of
  `precompute.py` on #21's 40 frames replaces it with no app change.
- M5's CIs are its own frame bootstrap (percentile), not M6's `paired_bootstrap_ci`; the M4 rows
  carry no CI.

- DriveSPLIT rows need FU-3 (#11): M3's `select_mask` is on branch `m3/fu3-fu4-previt-backend`; M2's
  `encode_previt` is still open. Until both are merged `drivesplit` is listed with `available: false`.
- Intervention drift is M5's definition: against the model's own commentary teacher-forced
  (`a_self`), not against vanilla.
- Live mode holds one job at a time; a timed-out job keeps the worker until the GPU call returns.
- The precompute measures `ms_per_frame` on whatever GPU it runs on (shared workstation, bf16);
  the latency breakdown in the app comes from M6's profiler (`/api/profile`), not from these numbers.

---

## 🙏 Credits

- SimLingo (Renz et al., CVPR 2025) and the SimLingo dataset: *This work was made using the SimLingo
  dataset, provided by Wayve Technologies Ltd.*
- Team code reused as is: M5's causal audit (`drivesplit/causal`), M4's adapters
  (`drivesplit/calibration`), the shared budget rule (`drivesplit/budget.py`).

## 👤 Author

**Moamen A. Fouad Ali** (Member 3), E-JUST Computer Science and Engineering ·
[GitHub @MoamenFouad](https://github.com/MoamenFouad)

## 📄 License

Code: course project of the DriveSPLIT team (no open-source licence declared in this repository).
Data and anything derived from it: SimLingo Dataset Licence Agreement for Non-Commercial Use.
