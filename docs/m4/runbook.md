# M4 offline audit

Run from the repository root with the project virtual environment active. Set
`SIMLINGO_CKPT_FILE` to the released checkpoint file. The loader finds the matching
`.hydra/config.yaml` relative to that file. Use the SimLingo revision pinned in
`config.yaml` and the Python packages in `requirements-m5.txt`.

## Prepare the pinned sample

```powershell
$env:M4_DATA_ROOT = "$PWD/data/m4_extracted"
python scripts/m4_sample_junctions.py --index-csv <frame_index.csv>
python scripts/m5_extract_frames.py --csv data/m4/junction_frames.csv --archives <shard-directory> --out $env:M4_DATA_ROOT
python scripts/m4_checks.py
$env:M5_RUN_GPU = '1'
python -m pytest -q -s tests/calibration/test_adapters_gpu.py tests/calibration/test_audit_gpu.py
```

Keep the sampled CSV with the run inputs. The sampler prints the available and
selected counts by junction command and distance bin. If fewer than 300 junction
frames are available, coordinate with M6 to include more of the indexed shards.

## Time and run the grid

```powershell
python -m drivesplit.calibration.run_m4 calibration.audit.num_frames=20 calibration.audit.run_id=m4_smoke
python -m drivesplit.causal.run_grid --m4 calibration.audit.num_frames=20 causal.grid_m4.grid_id=m4_cis_smoke
```

Use `estimated_audit_hours` in the smoke audit summary and the CIS grid timing
to size the full run for the 10-hour budget. If needed, configure
`calibration.audit.method_rhos` to drop 0.35 from non-headline methods. If the
estimate still exceeds 10 hours, regenerate a smaller stratified CSV using
`calibration.audit.n_frames` in the sampler config. Keep the cut and the changed
sample in the experiment record. Use the same cell settings for the offline
audit and CIS.

```powershell
python -m drivesplit.calibration.run_m4 calibration.audit.run_id=m4_offline
python -m drivesplit.causal.run_grid --m4 causal.grid_m4.grid_id=m4_cis
python scripts/m4_report.py --run results/m4_offline --cis-grid results/m4_cis
```

Rerun an interrupted command with the same ID, pinned CSV and settings. Use a
new ID when changing settings or the code revision. For the follow-road CIS
split, extract a pinned command-4 CSV under the same data root and pass
`causal.grid_m4.follow_road_csv=<path>`. The M5 cell summaries retain the
`by_command` split and intervention skip counts. Check speed-donor availability
before interpreting CIS. Cells without valid CIS have an empty table entry.

The report uses true-command waypoint drift and the regenerated junction swaps
for CSI. The frame rows also retain held-commentary swaps and the per-layer
attention masses. Command attention covers the prompt token span changed by the
junction swaps. The offline D50 uses adherence across the predicted path
horizon. The paper's commitment gap uses M1's closed-loop attempts.

With PyTorch 2.2 on CUDA, deterministic inference accumulates the two waypoint
heads on CPU. The synchronized wall-clock includes those transfers.

For check-in, share the offline report, CSV selection and cell summaries. Include
the audit and CIS run IDs, any grid cuts, and attention replay mismatch counts.

## Final comparison

Set `vision.checkpoint_path` and `calibration.final.split_backend_factory`
in the run config using the Phase 2 model handoff. Launch the offline and CIS
grids with the same config and pinned frames.

```powershell
python -m drivesplit.calibration.run_m4 --config <run-config.yaml> --final --baseline-run results/m4_offline calibration.audit.run_id=m4_final
python -m drivesplit.causal.run_grid --config <run-config.yaml> --m4 --final --baseline-run results/m4_offline causal.grid_m4.grid_id=m4_final_cis
python scripts/m4_reproduce.py --config <run-config.yaml> --run results/m4_final --baseline-run results/m4_offline --grid results/m4_final_cis --junction-suite <attempt-results.json> --out results/m4_final/paper
```

The final offline runner checks both SPLIT variants against uncompressed
SimLingo before logging compressed results. It records the selected baseline
and uses seeds 42, 43 and 44 for the SPLIT policies with the default config.
