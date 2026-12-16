import pytest

from drivesplit.calibration.cost import (
    QWEN2_0_5B,
    kv_cache_mb,
    llm_nonembed_params,
    llm_prefill_tflops,
)


def test_nonembed_params_matches_hand_count():
    assert llm_nonembed_params() == 357_826_560


def test_kv_cache_mb_1000_tokens_fp16():
    assert kv_cache_mb(1000) == pytest.approx(11.71875)


def test_prefill_tflops_1000_tokens():
    expected = (2 * 357_826_560 * 1000 + 2 * 24 * 1000**2 * 896) / 1e12
    assert llm_prefill_tflops(1000) == pytest.approx(expected)


def test_prefill_tflops_rejects_negative_seq_len():
    with pytest.raises(ValueError):
        llm_prefill_tflops(-1)


def test_kv_cache_mb_rejects_negative_seq_len():
    with pytest.raises(ValueError):
        kv_cache_mb(-1)
