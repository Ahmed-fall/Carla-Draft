"""Patch-area Log-Bias ablation for SimLingo audit adapters."""

import numpy as np
import torch

from drivesplit.calibration.area_log_bias import compute_area_log_bias
from drivesplit.causal.adapters.random_split import RandomSplitAdapter
from drivesplit.causal.adapters.simlingo_adapter import IMG_CONTEXT_TOKEN


def image_slot_positions(prompt_ids, img_context_id):
    return (prompt_ids[0] == img_context_id).nonzero(as_tuple=True)[0]


def area_k_of(adapter):
    if isinstance(adapter, RandomSplitAdapter):
        mask = adapter._mask
        if mask is None:
            return None
        half = int(np.sqrt(adapter.n_blocks // adapter.n_tiles))
        block_grid = mask.reshape(adapter.n_tiles, half, half)
        merged = block_grid.repeat(2, axis=1).repeat(2, axis=2)
        area = np.where(merged, 0, 1)
        area[:, ::2, ::2] = np.where(block_grid, 4, 1)
        return torch.from_numpy(area[area > 0])
    reduction = getattr(adapter, "last_reduction", None)
    return None if reduction is None else reduction.area_k


class LogBiasAdapter:
    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name + "+logbias"

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def _run(self, fn, prep, *args, **kwargs):
        from drivesplit.calibration.attention import key_bias

        if self.num_image_tokens == getattr(self, "full_tokens", self.num_image_tokens) or self.inner.name == "lofi":
            return fn(prep, *args, **kwargs)

        positions = image_slot_positions(prep.prompt_ids, self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN))
        bias = None

        def prompt_bias():
            nonlocal bias
            if bias is None:
                area = area_k_of(self.inner)
                if area is None or area.numel() != positions.numel():
                    raise RuntimeError("Token areas must match the image slots in the prompt")
                bias = torch.zeros(prep.prompt_ids.shape[-1], device=self.device)
                bias[positions.to(self.device)] = compute_area_log_bias(area).to(bias)
            return bias

        with key_bias(self.model, prompt_bias):
            return fn(prep, *args, **kwargs)

    def generate(self, prep, **kwargs):
        return self._run(self.inner.generate, prep, **kwargs)

    def teacher_force(self, prep, commentary=None, **kwargs):
        return self._run(self.inner.teacher_force, prep, commentary, **kwargs)
