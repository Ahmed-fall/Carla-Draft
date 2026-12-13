"""Member 6: 10,000-Resample Paired Bootstrap Confidence Intervals."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Dict, Sequence


@dataclass
class BootstrapCI:
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value_two_sided: float
    num_resamples: int
    confidence_level: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def paired_bootstrap_ci(
    method_scores: Sequence[float],
    baseline_scores: Sequence[float],
    *,
    num_resamples: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Compute paired bootstrap CI for `mean(method_scores - baseline_scores)`.

    Uses NumPy when installed for speed; falls back to pure-Python stdlib otherwise.
    """
    if len(method_scores) != len(baseline_scores) or len(method_scores) == 0:
        raise ValueError("method_scores and baseline_scores must have equal non-zero length.")

    n = len(method_scores)
    diffs = [float(a) - float(b) for a, b in zip(method_scores, baseline_scores)]
    obs_mean = sum(diffs) / n
    alpha = 1.0 - confidence_level

    try:
        import numpy as np  # type: ignore

        rng = np.random.default_rng(seed)
        arr = np.asarray(diffs, dtype=np.float64)
        idx = rng.integers(0, n, size=(num_resamples, n))
        boot_means = arr[idx].mean(axis=1)
        ci_low = float(np.quantile(boot_means, alpha / 2.0))
        ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
        p_pos = float(np.mean(boot_means <= 0.0))
        p_neg = float(np.mean(boot_means >= 0.0))
        p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    except ImportError:
        rng = random.Random(seed)
        boot_means_py = []
        for _ in range(num_resamples):
            sample_sum = 0.0
            for _ in range(n):
                sample_sum += diffs[rng.randrange(n)]
            boot_means_py.append(sample_sum / n)
        boot_means_py.sort()
        low_i = max(0, min(num_resamples - 1, int(round((alpha / 2.0) * (num_resamples - 1)))))
        high_i = max(0, min(num_resamples - 1, int(round((1.0 - alpha / 2.0) * (num_resamples - 1)))))
        ci_low = boot_means_py[low_i]
        ci_high = boot_means_py[high_i]
        p_pos = sum(1 for v in boot_means_py if v <= 0.0) / num_resamples
        p_neg = sum(1 for v in boot_means_py if v >= 0.0) / num_resamples
        p_val = min(1.0, 2.0 * min(p_pos, p_neg))

    return BootstrapCI(
        mean_diff=obs_mean,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value_two_sided=p_val,
        num_resamples=num_resamples,
        confidence_level=confidence_level,
    )
