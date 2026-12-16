# Reproduce the M4 paper outputs

```powershell
python scripts/m4_reproduce.py --run results/m4_final --baseline-run results/m4_offline --grid results/m4_cis --junction-suite <attempt-results.json> --out results/m4_final/paper
```

The offline table and token-budget trade-off plots support the matched-budget
comparison. The adherence curves and commitment-gap figure support the command
audit. Use the paired Log-Bias figure in the ablation section. The master table
records the baseline selected by path ADE at ρ = 0.5, with CSI breaking ties.

The junction input contains executed attempts with configuration ID, seed,
junction ID, command, starting distance and measured speed. Supply either
`success` or M1's trial outcome fields. By default, the comparison joins on
`method@rho`, for example `apt@0.5`. Use
`calibration.final.junction_config_ids` to map a method and budget to a different
suite configuration ID. Gap rows retain their speed bin.

For measured CUDA timings, pass `--profiler` with a CSV containing `method`,
`rho_target` and `ms_per_frame`. The manifest records the experiment commit,
report-generation commit and config file hash. Keep the frozen source folders
and config with the paper outputs.
