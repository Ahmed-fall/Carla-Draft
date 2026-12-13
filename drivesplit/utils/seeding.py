"""Deterministic seeding across Python, NumPy, and PyTorch (fixed seeds: 42, 43, 44)."""

from __future__ import annotations

import os
import random

FIXED_SEEDS = (42, 43, 44)


def seed_everything(seed: int = 42, deterministic_cuda: bool = True) -> int:
    """Seed stdlib, NumPy, and PyTorch (when installed) for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic_cuda:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    return seed
