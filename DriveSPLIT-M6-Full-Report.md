# DriveSPLIT
## Member 6 technical report
Shared DataLoader, GPU profiling, and statistical reporting

**Youssef Hosny Abdelhamed | Member 6 | 18 December 2026**

### Scope and current status

DriveSPLIT investigates whether a context-aware patch splitter can reduce visual computation before the Vision Transformer while preserving driving accuracy, visual grounding, and command adherence. Member 6 provides the shared offline data pipeline, the GPU measurements, and the statistical reporting needed to evaluate that claim.

**The 10,000-frame vanilla SimLingo benchmark is complete.** The recorded GPU latency averaged **2,281.291 ms per frame**, including **179.901 ms** for InternViT. Vision accounted for **7.886%** of measured GPU time. A matched comparison with the integrated DriveSPLIT checkpoint is still pending.

| Project phase | Member 6 status |
|---|---|
| Phase 0 · Data and profiling | The pinned 10,000-frame cohort, shared DataLoader, vanilla predictions, timing records, and baseline report are ready. The branch patch has been checked against the supplied team main snapshot. |
| Phase 1 · Offline comparison | The reporting tools are ready. Matched GPU measurements, Pareto plots for compressed models, and actual patch overlays require the integrated checkpoint and its splitter coordinates. |
| Phase 2 · Closed-loop statistics | Paired, route-clustered analysis is ready. It requires the team's completed route-by-seed exports. |
| Phase 3 · Results freeze | The baseline tables and figures are available. The final tables and figures depend on completed comparisons. |

### Handoff

The team branch package includes the DataLoader integration, indexing utilities, statistical tools, reproduction notebook and benchmark summary. The shared CSV is `results/experiment_log.csv`. It preserves the team's existing columns and appends profiling details. The verified 10,000-frame result has run ID `aefd3794eff84fd691876be91e36a90e`.

<!-- pagebreak -->

# Stage 1 · Offline data

Three pinned SimLingo training archives supplied the validated pool of **45,150 image/measurement pairs across 613 routes**. The selected cohort has **10,000 frames across 610 routes**. It retains the official training split.

| Source scenario | Compressed size | Selected frames |
|---|---:|---:|
| OppositeVehicleRunningRedLight | 4.715 GB | 3,512 |
| SignalizedJunctionLeftTurn | 6.295 GB | 3,009 |
| SignalizedJunctionRightTurn | 7.386 GB | 3,479 |
| Total | 18.396 GB | 10,000 |

The completed inference run extracted **20,000 files**, one front-camera image and one measurements file per frame. Download and checksum verification took **214.6 seconds** across the three archives. Selective extraction took **89.9 seconds**. The prediction and timing files each contain 10,000 unique sample IDs matching the manifest.

| Data or metadata | How it is used |
|---|---|
| Front-camera JPEG and measurements JSON | The shared loader decodes and tiles the image using SimLingo preprocessing. It reads ego speed, the navigation command and route target points from the measurements. |
| Stable sample and route IDs | Identify frames, preserve split boundaries, pair model results, and group correlated frames for confidence intervals. |
| Junction distance | Available for 9,490 frames. The index records the source of the value, using the stored distance where available or an observed-trajectory estimate where supported. This is offline analysis metadata. |
| Waypoint references | Available for 8,194 frames. Missing references are masked during scoring. |
| Hazard boxes and commentary | Use matching files for hazard recall, patch overlays, or training and audits that require reference language. |

The original 10,000-frame DataLoader pass measured **53.96 frames/s** with **700.6 MiB** peak observed process RSS. The new SQLite-backed index was verified against all **10,000 rows** and **8,194 waypoint records**. Workstation disk throughput and expanded-corpus performance are still to be measured.

<!-- pagebreak -->

# Stage 2 · Profiling and statistics

The full-cohort baseline used **one Tesla T4**, FP16, eager attention, batch size 1, seed 42, target-waypoint prompts, and 20 warm-up iterations. The model was the released vanilla SimLingo checkpoint. The profiler timed CUDA stages separately and recorded end-to-end latency with a wall clock.

| Metric | Measured result |
|---|---:|
| InternViT forward | 179.901 ms |
| LLM prefill | 92.320 ms |
| Autoregressive decode | 1,875.288 ms |
| Final action LLM pass | 87.259 ms |
| Total GPU latency | 2,281.291 ms |
| End-to-end wall latency | 2,302.072 ms |
| GPU latency p50 / p95 | 2,187.319 / 3,685.453 ms |
| Throughput | 0.434 frames/s |
| Peak allocated / reserved VRAM | 2.025 / 3.619 GiB |
| Peak observed transient KV cache | 7.50 MiB |

The vanilla model recomputes the language prefix during greedy decoding and averaged **23.84 output tokens per frame**. Decode was the largest measured stage. The ViT share measures the direct opportunity in the vision encoder. A pre-ViT change may also alter downstream token cost, which requires a matched end-to-end measurement.

### Baseline uncertainty

The intervals below were calculated from the saved per-frame records using **10,000 route-clustered bootstrap resamples**, seed 42, with 95% percentile intervals. Each resample selects routes with replacement and includes their frames. Estimates remain frame-weighted.

| Metric | Point estimate | 95% interval |
|---|---:|---:|
| Mean end-to-end latency | 2,302.1 ms | 2,232.0 to 2,375.4 ms |
| Vision share of GPU latency | 7.886% | 7.641% to 8.136% |
| Speed-waypoint error against reference, ADE | 2.835 m | 2.136 to 3.530 m |
| Speed-waypoint error against reference, FDE | 5.559 m | 4.117 to 7.036 m |

The waypoint rows describe agreement with available labels on the training cohort. The team's offline **action drift** uses paired predictions from the compressed model and vanilla SimLingo on the same frames. Closed-loop metrics such as DS, SR, PSR and D50 require the team's simulation runs.

<!-- pagebreak -->

# Stage 3 · Workstation setup

### 1. Prepare the environment and storage

Check out the M6 branch in the team repository and follow the team's environment setup. Record the repository revision, Python, PyTorch, CUDA and GPU model. Prepare a shared data directory on the SSD. The examples below use `/data/simlingo`. Keep checkpoints and raw data outside Git.

Use separate folders for original archives, extracted files and indexes. Check free space before preparing additional shards. The compressed transfer size and the extracted disk footprint are separate measurements.

### 2. Reproduce the pinned 10,000-frame input

Put `manifest_10000.csv` in `/data/simlingo/indices`, with the reference waypoint sidecar of the same stem beside it when evaluating against labels. Place the original raw archives in `/data/simlingo/archives`. If the files have a `.tar.gz.bin` suffix, make symlinks with their original `.tar.gz` names so the team extractor can find them without copying the archives.

From the team repository root, extract the RGB and measurement files for the inference baseline:

```bash
python scripts/m5_extract_frames.py \
  --csv /data/simlingo/indices/manifest_10000.csv \
  --archives /data/simlingo/archives \
  --out /data/simlingo/extracted --skip-commentary
```

For workflows that read reference commentary, place the matching commentary archives in the archive directory and omit `--skip-commentary`. Extract the matching `boxes/` annotations for hazard recall or overlays. Keep the relative paths used by the team loader. The vision-only inference path reads the front camera and the supported driving context.

### 3. Build the disk-backed index

With the extracted files and matching manifest in place, build the training index. The builder checks required fields and rejects duplicate sample IDs. Use a new SQLite filename for each rebuild.

```bash
python -m drivesplit.profiling.scalable_dataloader build \
  /data/simlingo/train.sqlite \
  /data/simlingo/indices/manifest_10000.csv --split train
```

The pinned cohort contains only training data. Build a separate `validation.sqlite` with `--split validation` when official validation manifests are available.

<!-- pagebreak -->

# Stage 4 · Verify and scale

### 4. Check the first PyTorch batch

Start with a single sample per batch and zero workers to make file or preprocessing errors easy to locate. Using the team's `config.yaml` from the repository root:

```python
from pathlib import Path
import yaml
from drivesplit.profiling.scalable_dataloader import build_scalable_dataloader

cfg = yaml.safe_load(Path("config.yaml").read_text())
cfg.setdefault("profiling", {}).update(batch_size=1, num_workers=0)
loader = build_scalable_dataloader(
    cfg,
    index_path="/data/simlingo/train.sqlite",
    data_dir="/data/simlingo/extracted",
)
assert len(loader.dataset) == 10_000
batch = next(iter(loader))
print(batch["sample_id"], batch["images"].shape, batch["command"])
```

For other cohorts, compare the loader length with that cohort's manifest. Check frame IDs, image tensor shapes and optional label masks. Run a short sweep across routes, then measure loader throughput and memory with the intended worker count. Test the model on five frames before reproducing the pinned 100-frame latency benchmark on the workstation.

### 5. Expand when the experiment needs more coverage

Use `scripts/simlingo_release_catalog.py` to inventory the pinned release. For each additional shard, extract the required modalities under a shard-named directory and generate a manifest with the M6 toolkit’s `m6.index_dataset` module. The SQLite builder accepts multiple CSVs in one command. Keep official training and validation manifests separate, preserve route IDs, and combine non-overlapping manifests of the same split into a new SQLite index. Check the file layout and sample coverage on each archive family before scaling up. The full release has yet to be validated end to end on the workstation.

### 6. Compare the integrated models

Profile vanilla SimLingo and DriveSPLIT on the same workstation with the same frame IDs, precision, prompt mode, batch size, decoding settings and warm-up. Report absolute latency and memory alongside the speedup, token counts and paired uncertainty. Keep the raw dataset and model weights outside Git. Record each completed run in `results/experiment_log.csv`.

### Reproducibility record

SimLingo source revision `743b243afd6cf5ff51b9fa1f8cac86f22d569684`. Dataset revision `796abab62acaddb6183d0d01c9b43a622c5c58c8`. Checkpoint revision `26c7c89e797d4e25bbf640013317af8da26a5454`, epoch 013. Metrics and frame coverage were verified against the completed 10,000-frame output archive.
