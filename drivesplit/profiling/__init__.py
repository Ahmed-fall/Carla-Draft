"""Member 6: Shared Offline DataLoader, CUDA Profiler, and Bootstrap CIs."""

from drivesplit.profiling.bootstrap import BootstrapCI, paired_bootstrap_ci
from drivesplit.profiling.cuda_profiler import StageLatencyProfiler, estimate_kv_cache_mb
from drivesplit.profiling.dataloader import build_offline_dataloader

__all__ = [
    "BootstrapCI",
    "StageLatencyProfiler",
    "build_offline_dataloader",
    "estimate_kv_cache_mb",
    "paired_bootstrap_ci",
]
