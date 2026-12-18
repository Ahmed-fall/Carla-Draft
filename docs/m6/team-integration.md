# M6 integration on the supplied team main

The shared offline default is the committed 10,000-frame training manifest:
`data/index/m6/manifest_10000.csv` with SHA-256
`b6bc8b46dcbf665c9831ccfcd5b993b602af2289ff4f61ea0770716dc6f56469`.
Its trajectory sidecar is `manifest_10000_trajectories.jsonl` and contains 8,194
reference waypoint records. The pinned dataset revision is
`796abab62acaddb6183d0d01c9b43a622c5c58c8`.

The 100-frame manifest is retained for quick profiling and smoke tests. M4/M5
use the explicitly pinned `m6_junction_20.csv` pilot and `m6_junction_500.csv`
cohort; neither is replaced by the 10K default. The separate CIS follow-road
pilot is `m6_follow_road_20.csv`, generated with seed 42 from command-4 rows.

## M2 and M6 shared loader

Use `drivesplit.profiling.dataloader.build_offline_dataloader(cfg)`. Set
`paths.offline_data_dir` to the extracted data directory. The repository
configuration sets `paths.offline_manifest` to the 10K CSV explicitly. The
loader accepts both the
shard-prefixed layout from the Kaggle setup and the original archive-member layout
from the team extractor. To recreate the former, use `m6.download_dataset` and
the `manifest_10000.csv` supplied in the original Phase 0 package. Store the
optional `manifest_10000_trajectories.jsonl` alongside the CSV. For a quick
smoke test, override `paths.offline_manifest=data/index/m6/manifest_profile_100.csv`.

The original result archive is `DriveSPLIT-M6-10000-results.zip`; it contains
the manifest, sidecar, predictions, profiling records and environment metadata.
The archive SHA-256 is
`b3109521549872bb4fb28b71f2f671bce98609c307c76aaf45f8d5837c19405a`.

The loader reuses the team SimLingo adapter's JPEG decoder, crop and native tiling.
It reads exact ego speed, target points and navigation commands from the measurement
JSON. The ego tensor has speed in slot zero and zeros in the other slots, for which
no measurement is supplied here. Preserve the navigation values with
`NavInput.build(batch["target_points"], batch["command"], next_command=batch["next_command"])`.
When the speed waypoint labels exist they are ten ego-frame xy positions in metres.
Use `has_gt_speed_waypoints` to exclude missing labels. The real dataset does
not supply a separate supervised path label.

## M4 pilot

The committed `data/index/m6/m6_junction_20.csv` covers all 12 command/distance
strata. It is the prefix of the pinned 500-frame manifest. Use the manifest directly
and retain the hashes in `m6_junction_provenance.json`. For fresh selections the
team sampler accepts recorded distance on M6 indices. It retains the legacy
target-waypoint distance behavior for legacy indices.

From the repo root, with the team runtime and released SimLingo checkpoint configured:

```bash
python scripts/m5_extract_frames.py --csv data/index/m6/m6_junction_20.csv --archives /path/to/shards --out /path/to/pilot --skip-commentary
python -m drivesplit.calibration.run_m4 calibration.audit.frames_csv=data/index/m6/m6_junction_20.csv calibration.audit.data_root=/path/to/pilot calibration.audit.num_frames=20 calibration.audit.run_id=m4_m6_pilot
```

The standalone M4 audit generates reasoning and may read the RGB and measurements
alone. The causal/CIS grid requires the matching commentary archives, so use the
extractor without `--skip-commentary` for that workflow. M4's audit applies
recorded junction distance for offline metrics on M6 rows. The model's navigation
prompt still uses its existing target-point-derived command distance.

Use the M4 command-mode vanilla results on the same pilot or 500-frame cohort
for paired action comparisons. The shipped 100-frame Kaggle cache used
target-waypoint prompts and applies to that separate timing cohort.

## Follow-road CIS pilot

`data/index/m6/m6_follow_road_20.csv` contains 20 command-4 frames selected
from the 5,000 command-4 rows in the 10K manifest. The deterministic procedure
sorts eligible rows by `sample_id`, uses `random.Random(42).sample`, and sorts
the selected rows again by `sample_id`. The source and output hashes, selected
IDs, and command distribution are recorded in
`m6_follow_road_20_provenance.json`. Regenerate it with:

```bash
python scripts/pin_follow_road_cohort.py \
  data/index/m6/manifest_10000.csv \
  data/index/m6/m6_follow_road_20.csv --count 20 --seed 42
```

The full M6 index and archived prediction/profiling ID checks are reproducible
with `python scripts/validate_m6_index.py`. Build a disk-backed index without
copying images into Git:

```bash
python -m drivesplit.profiling.scalable_dataloader build \
  /path/to/train.sqlite data/index/m6/manifest_10000.csv --split train
```

The builder reads the sibling trajectory sidecar when present. RGB,
measurements, boxes and commentary remain external dataset artifacts; this
checkout does not claim those files are locally available.

## Legacy M5 labels

`python scripts/m6_relabel_legacy_index.py original.csv corrected.csv` uses
M5's leading-verb lexicon, preserves the original decision column and prints a
transition summary. It expects the exact legacy CSV with commentary and a
pinned SimLingo checkout for the lexicon. M5 continues to read speed from the
measurement files. The legacy input was absent from the supplied archive, so
no corrected real legacy rows are claimed here.

## Reporting

See [reporting.md](reporting.md) for paired offline and closed-loop reporting,
route-clustered intervals and hazard overlays. To convert one real M4 cell:

```bash
python -m drivesplit.profiling.reporting.integration m4-export results/m4_m6_pilot/CELL/frames.parquet data/index/m6/m6_junction_20.csv ACTUAL_RUN_ID results/m4_m6_pilot/ACTUAL_RUN_ID.jsonl
```

The converter pairs the un-swapped generated actions by pinned IDs. It enforces
complete coverage and leaves timing to the matched CUDA/wall timing inputs.

## Validation scope

The CPU tests cover old and new indices, shared extraction paths, the real
100-frame cache, M4 Parquet conversion and the relabeling rule. The GPU pilot,
real legacy relabeling, and measurements of compressed models require the
corresponding archives, checkpoint/runtime, and team exports.
