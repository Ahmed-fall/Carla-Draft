"""Install the DriveSPLIT bridge into an external pinned SimLingo module."""
from __future__ import annotations

import os
import time
from typing import Any

import torch

from drivesplit.integration.simlingo_hooks import compact_image_placeholders
from drivesplit.integration.simlingo_runtime import extract_simlingo_visual_features


def install(model_class: Any) -> None:
    """Wrap ``replace_placeholder_tokens`` while preserving vanilla exactly."""
    if getattr(model_class, "_drivesplit_external_patch", False):
        return
    original = model_class.replace_placeholder_tokens

    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        mode = os.environ.get("DRIVESPLIT_VISION_MODE", "vanilla").strip().lower()
        if mode in {"", "vanilla"}:
            self._drivesplit_last_stats = {}
            return original(self, *args, **kwargs)
        adaptor = kwargs.get("adaptor_dict", args[0] if args else None)
        pixel_values = kwargs.get("pixel_values", args[1] if len(args) > 1 else None)
        if adaptor is None or pixel_values is None:
            raise ValueError("DriveSPLIT mode requires adaptor_dict and pixel_values")
        language = adaptor["language_inputs"]
        input_ids = adaptor["language__ids"]
        tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        self.tokenizer = tokenizer
        self.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        batch = int(input_ids.shape[0])
        if pixel_values.ndim != 6 or int(pixel_values.shape[1]) != 1:
            raise ValueError(f"DriveSPLIT restricted path expects [B,1,NP,C,H,W], got {tuple(pixel_values.shape)}")
        tiles = pixel_values.reshape(batch * int(pixel_values.shape[2]), *pixel_values.shape[3:])
        bridge_start = time.perf_counter()
        if tiles.is_cuda:
            patchifier_start = torch.cuda.Event(enable_timing=True)
            patchifier_end = torch.cuda.Event(enable_timing=True)
            patchifier_start.record()
        else:  # pragma: no cover - the external validation requires CUDA
            patchifier_start = patchifier_end = None
        features = extract_simlingo_visual_features(
            self,
            tiles,
            mode=mode,
            rho=float(os.environ.get("DRIVESPLIT_RHO", "0.70")),
        )
        if patchifier_start is not None:
            patchifier_end.record()
            patchifier_end.synchronize()
        stage_recorders = list(getattr(self, "_drivesplit_stage_recorders", []) or [])
        if not stage_recorders:
            last_recorder = getattr(getattr(self, "_drivesplit_patchifier", None), "_drivesplit_last_stage_recorder", None)
            if last_recorder is not None:
                stage_recorders = [last_recorder]
        stage_cpu_ms = {}
        stage_gpu_ms = {}
        if stage_recorders:
            names = sorted({name for recorder in stage_recorders for name in getattr(recorder, "cpu", {})})
            for name in names:
                cpu_values = [float(recorder.cpu[name]) for recorder in stage_recorders if name in recorder.cpu]
                gpu_values = [float(recorder.gpu_results()[name]) for recorder in stage_recorders if name in recorder.gpu_results()]
                if cpu_values:
                    stage_cpu_ms[name] = sum(cpu_values)
                if gpu_values:
                    stage_gpu_ms[name] = sum(gpu_values)
        feature_bridge_cpu_ms = (time.perf_counter() - bridge_start) * 1000.0
        per_sample = []
        offset = 0
        for _b in range(batch):
            n_tiles = int(pixel_values.shape[2])
            per_sample.append(features[offset:offset + n_tiles].reshape(-1, features.shape[-1]))
            offset += n_tiles
        counts = [int(x.shape[0]) for x in per_sample]
        self._drivesplit_last_stats = {
            "mode": mode,
            "rho": float(os.environ.get("DRIVESPLIT_RHO", "0.70")),
            "visual_tokens_per_sample": counts,
            "visual_tokens_total": int(sum(counts)),
            "placeholder_tokens_before": [
                int((input_ids[b] == int(self.img_context_token_id)).sum().item())
                for b in range(batch)
            ],
            "patchifier_ms": (patchifier_start.elapsed_time(patchifier_end)
                              if patchifier_start is not None else None),
            "stage_cpu_ms": stage_cpu_ms,
            "stage_gpu_ms": stage_gpu_ms,
            "selection_records": list(getattr(self, "_drivesplit_selection_records", []) or []),
        }
        self._drivesplit_last_stats["feature_bridge_cpu_ms"] = feature_bridge_cpu_ms
        compact_start = time.perf_counter()
        compact = compact_image_placeholders(
            input_ids,
            image_token_id=int(self.img_context_token_id),
            visual_token_counts=counts,
            attention_mask=adaptor.get("language_inputs_mask"),
            pad_token_id=int(getattr(tokenizer, "pad_token_id", 0) or 0),
        )
        placeholder_compaction_cpu_ms = (time.perf_counter() - compact_start) * 1000.0
        rebuilt = language.new_zeros((batch, compact.input_ids.shape[1], language.shape[-1]))
        insertion_start = time.perf_counter()
        for b, keep in enumerate(compact.keep_masks):
            kept = language[b][keep]
            rebuilt[b, :kept.shape[0]] = kept
            image_pos = torch.where(compact.input_ids[b] == int(self.img_context_token_id))[0]
            if int(image_pos.numel()) != counts[b]:
                raise RuntimeError(f"placeholder compaction mismatch for sample {b}")
            rebuilt[b, image_pos] = per_sample[b].to(device=rebuilt.device, dtype=rebuilt.dtype)
        insertion_cpu_ms = (time.perf_counter() - insertion_start) * 1000.0
        adaptor["language_inputs"] = rebuilt
        adaptor["language__ids"] = compact.input_ids
        adaptor["language_inputs_mask"] = compact.attention_mask
        adaptor["inputs_mask"] = compact.attention_mask
        adaptor["language_position_ids"] = compact.position_ids
        self._drivesplit_last_stats.update({
            "placeholder_tokens_after": (compact.input_ids == self.img_context_token_id).sum(1).tolist(),
            "pre_vit_spatial_per_tile": self._drivesplit_vit_counts if mode.startswith("adaptive") else [1024] * len(tiles),
            "attention_mask_lengths": [int(x.sum().item()) for x in compact.attention_mask],
            "position_id_lengths": [int(x.numel()) for x in compact.position_ids],
            "placeholder_compaction_cpu_ms": placeholder_compaction_cpu_ms,
            "image_token_insertion_cpu_ms": insertion_cpu_ms,
        })
        kwargs["adaptor_dict"] = adaptor
        kwargs["pixel_values"] = None
        if len(args) >= 1:
            args = (adaptor,) + args[1:]
        if len(args) >= 2:
            args = (args[0], None) + args[2:]
        return original(self, *args, **kwargs)

    model_class.replace_placeholder_tokens = wrapped
    model_class._drivesplit_external_patch = True

