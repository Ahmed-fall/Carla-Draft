# DriveSPLIT Results Directory

`experiment_log.csv` is the **single shared experiment ledger** for all 6 members (Integration Rule 4).

The canonical Phase 0 vanilla baseline is run `aefd3794eff84fd691876be91e36a90e` (10,000 frames). The historical 100-frame pilot `98ceb830e4ae41b7945b8237c17be0dd` remains in the ledger for smoke tests and workstation debugging only.

Every GPU / CARLA run on the workstation MUST append a row using `drivesplit.utils.experiment_logger.log_experiment_run(...)` before results are discussed at check-ins.

Columns:
- Provenance: `run_id`, `timestamp_utc`, `git_commit`, `git_dirty`, `member`, `phase`, `method`, `seed`, `rho`, `eval_mode`, `split`
- Offline waypoint & command metrics (M2/M3/M4): `ade`, `fde`, `csi`, `cis`, `cfr`, `budget_error`, `cmd_attn_mass`
- Closed-loop CARLA & junction suite metrics (M1): `ds`, `sr`, `rc`, `is_score`, `psr`, `d50_m`, `d_feas_m`, `commitment_gap_m`, `comfort_jerk`, `stopping_dist_m`
- Latency & memory profiling (M6): `ms_per_frame`, `t_vit_ms`, `t_prefill_ms`, `t_decode_ms`, `peak_vram_gb`, `kv_cache_mb`
- Causal grounding metrics (M5): `d_cmd`, `shortcut_ratio`, `injection_ade`
- Freeform: `notes`
