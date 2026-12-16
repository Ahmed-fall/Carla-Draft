import subprocess, sys

def test_logger_imports_in_a_fresh_interpreter():
    r = subprocess.run([sys.executable, "-c", "import drivesplit.utils.experiment_logger"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

def test_logger_writes_a_row(tmp_path):
    from drivesplit.utils.experiment_logger import log_experiment_run, read_experiment_log
    csv = tmp_path / "log.csv"
    log_experiment_run(run_id="t", member="M4", phase="phase0", method="apt", seed=42, rho=0.5, csv_path=csv)
    assert read_experiment_log(csv)[0]["method"] == "apt"
