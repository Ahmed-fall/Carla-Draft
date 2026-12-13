# DriveSPLIT Results Directory

`experiment_log.csv` is the **single shared experiment ledger** for all 6 members (Integration Rule 3).

Every GPU / CARLA run MUST append a row using `drivesplit.utils.experiment_logger.log_experiment_run(...)` before results are discussed at check-ins.

Columns:
- Provenance: `run_id`, `timestamp_utc`, `git_commit`, `git_dirty`, `member`, `phase`, `method`, `seed`, `rho`, `eval_mode`, `split`
- Offline metrics: `ade`, `fde`, `budget_error`
- Closed-loop CARLA metrics (M1): `ds`, `sr`, `rc`, `is_score`, `comfort_jerk`, `stopping_dist_m`
- Latency & memory profiling (M6): `ms_per_frame`, `t_vit_ms`, `t_prefill_ms`, `t_decode_ms`, `peak_vram_gb`, `kv_cache_mb`
- Causal grounding metrics (M5): `shortcut_ratio`, `injection_ade`
- Freeform: `notes`
