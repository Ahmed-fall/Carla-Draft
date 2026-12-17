"""Run precision (docs/DECISIONS.md D8): fp32 for the Phase-0 gate only, bf16 for the offline tables."""

from drivesplit.config import load_config


def test_phase0_is_fp32_and_the_offline_tables_are_bf16():
    causal = load_config()["causal"]
    assert causal["phase0"]["dtype"] == "fp32"
    assert causal["phase1"]["dtype"] == "bf16"
    assert causal["grid"]["dtype"] == "bf16"
