"""Analytic compute and memory cost model for the Qwen2-0.5B LLM.

Used to report prefill TFLOPs and KV-cache size per compression ratio.
"""

from drivesplit.profiling.cuda_profiler import estimate_kv_cache_mb

QWEN2_0_5B = dict(layers=24, hidden=896, heads=14, kv_heads=2, head_dim=64, intermediate=4864)


def llm_nonembed_params(c=QWEN2_0_5B) -> int:
    """Non-embedding matmul weight count of the LLM.

    Counts matmul weights only: per layer the q and o projections (hidden x hidden),
    the k and v projections (hidden x kv_heads*head_dim), and the three MLP matrices
    (3 * hidden * intermediate), multiplied by the number of layers.
    Biases, RMSNorm gains, embeddings and the lm_head are NOT counted.
    """
    hidden = c["hidden"]
    kv_dim = c["kv_heads"] * c["head_dim"]
    per_layer = 2 * hidden * hidden + 2 * hidden * kv_dim + 3 * hidden * c["intermediate"]
    return c["layers"] * per_layer


def llm_prefill_tflops(seq_len: int, c=QWEN2_0_5B) -> float:
    """Prefill compute in TFLOPs for a sequence of seq_len tokens.

    Linear layers: 2 * P * L, where P is llm_nonembed_params(c).
    Causal attention: QK^T and AV are each halved, giving 2 * layers * L^2 * heads * head_dim.
    """
    if seq_len < 0:
        raise ValueError(f"seq_len must be >= 0, got {seq_len}")
    params = llm_nonembed_params(c)
    linear_flops = 2 * params * seq_len
    attn_flops = 2 * c["layers"] * seq_len**2 * c["heads"] * c["head_dim"]
    return (linear_flops + attn_flops) / 1e12


def kv_cache_mb(seq_len: int, bytes_per_el: int = 2, c=QWEN2_0_5B) -> float:
    """KV-cache footprint in MB for seq_len tokens. Delegates to the M6 profiler formula."""
    if seq_len < 0:
        raise ValueError(f"seq_len must be >= 0, got {seq_len}")
    return estimate_kv_cache_mb(
        seq_len,
        num_layers=c["layers"],
        num_kv_heads=c["kv_heads"],
        head_dim=c["head_dim"],
        bytes_per_elem=bytes_per_el,
    )
