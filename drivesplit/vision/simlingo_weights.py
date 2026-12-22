"""SimLingo checkpoint weight loader for DriveSPLIT (vision encoder + mlp1 only).

This module extracts the InternVL/InternViT vision encoder and MLP1 projector
weights from a SimLingo checkpoint payload and loads them into an InternVL2-like
HF model (AutoModel) used by M2 teacher/reference scripts.

IMPORTANT (evidence / assumptions):
- Reconstructed from documented SimLingo checkpoint structure provided by project
  instructions; no SimLingo checkpoint loader existed in this repo before this file.
- Compatibility is ONLY confirmed after testing against the actual SimLingo checkpoint.
- This loader does NOT download weights, does NOT run training, and does NOT modify
  any checkpoint.

Documented/expected mapping:
  vision prefix: vision_model.image_encoder.model.vision_model.
  mlp1 prefix:   vision_model.image_encoder.model.mlp1.
  expected counts (when available): 340 vision tensors + 6 mlp1 tensors.

The loader is strict: it validates key mapping/counts, loads with strict=True, and
verifies loaded tensors exactly match checkpoint tensors.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore

VISION_PREFIX = "vision_model.image_encoder.model.vision_model."
MLP1_PREFIX = "vision_model.image_encoder.model.mlp1."
EXPECTED_VISION_TENSORS = 340
EXPECTED_MLP1_TENSORS = 6


@dataclass(frozen=True)
class SimLingoWeightLoadReport:
    checkpoint_path: str
    checkpoint_sha256: str
    weights_tag: str
    vision_tensors: int
    mlp1_tensors: int
    total_selected_tensors: int
    vision_prefix: str = VISION_PREFIX
    mlp1_prefix: str = MLP1_PREFIX

    def to_dict(self) -> Dict[str, Any]:
        return {
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "weights_tag": self.weights_tag,
            "vision_tensors": self.vision_tensors,
            "mlp1_tensors": self.mlp1_tensors,
            "total_selected_tensors": self.total_selected_tensors,
            "vision_prefix": self.vision_prefix,
            "mlp1_prefix": self.mlp1_prefix,
        }


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for drivesplit.vision.simlingo_weights")


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_state_dict(payload: Any) -> Mapping[str, Any]:
    if isinstance(payload, Mapping):
        # Common checkpoint wrappers.
        for key in ("state_dict", "model_state_dict", "model", "module"):
            inner = payload.get(key)
            if isinstance(inner, Mapping) and inner and all(isinstance(k, str) for k in inner.keys()):
                # Heuristic: looks like a state dict if values are tensors/tensor-like.
                if any(hasattr(v, "shape") for v in inner.values()):
                    return inner
        # Plain state dict.
        if payload and all(isinstance(k, str) for k in payload.keys()):
            if any(hasattr(v, "shape") for v in payload.values()):
                return payload
    raise ValueError(
        "Unsupported SimLingo checkpoint payload structure. Expected a tensor state_dict "
        "or a mapping containing a tensor state_dict under one of: state_dict/model_state_dict/model/module."
    )


def _select_and_strip(state_dict: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    vision: Dict[str, Any] = {}
    mlp1: Dict[str, Any] = {}
    for k, v in state_dict.items():
        if not isinstance(k, str):
            continue
        if k.startswith(VISION_PREFIX):
            vision[k[len(VISION_PREFIX):]] = v
        elif k.startswith(MLP1_PREFIX):
            mlp1[k[len(MLP1_PREFIX):]] = v
    return vision, mlp1


def _validate_tensor_counts(vision: Mapping[str, Any], mlp1: Mapping[str, Any], *, strict_counts: bool = True) -> None:
    if strict_counts:
        if len(vision) != EXPECTED_VISION_TENSORS:
            raise ValueError(
                f"SimLingo vision tensor count mismatch: expected {EXPECTED_VISION_TENSORS}, got {len(vision)}. "
                f"Refusing to load (strict count validation)."
            )
        if len(mlp1) != EXPECTED_MLP1_TENSORS:
            raise ValueError(
                f"SimLingo MLP1 tensor count mismatch: expected {EXPECTED_MLP1_TENSORS}, got {len(mlp1)}. "
                f"Refusing to load (strict count validation)."
            )
    else:
        if not vision or not mlp1:
            raise ValueError("SimLingo checkpoint selection produced empty vision/mlp1 tensors.")


def _assert_exact_tensor_equal(name: str, loaded: Any, expected: Any) -> None:
    if not hasattr(loaded, "shape") or not hasattr(expected, "shape"):
        raise TypeError(f"Tensor '{name}' is not tensor-like after load/check.")
    if tuple(loaded.shape) != tuple(expected.shape):
        raise ValueError(f"Tensor shape mismatch for '{name}': loaded={tuple(loaded.shape)} expected={tuple(expected.shape)}")
    if loaded.dtype != expected.dtype:
        raise ValueError(
            f"Tensor dtype mismatch for '{name}': loaded={loaded.dtype} expected={expected.dtype}. "
            "Refusing to cast for exact-equality verification."
        )
    expected_cmp = expected.to(device=loaded.device)
    if not torch.equal(loaded, expected_cmp):
        raise ValueError(f"Exact tensor equality check failed for '{name}'")


def load_simlingo_vision_weights_into_internvl(
    model: Any,
    checkpoint_path: str | Path,
    *,
    strict_counts: bool = True,
    verify_exact: bool = True,
    map_location: str | torch.device = "cpu",
) -> SimLingoWeightLoadReport:
    """Load SimLingo vision+mlp1 weights into an InternVL2-like HF model.

    The target model is expected to expose:
      - model.vision_model  (target for vision prefix)
      - model.mlp1          (target for mlp1 prefix)

    Returns a report including a stable weights tag derived from checkpoint SHA256
    plus selected tensor counts.
    """
    _require_torch()
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"SimLingo checkpoint not found: {ckpt_path}")

    ckpt_sha256 = compute_file_sha256(ckpt_path)
    try:
        payload = torch.load(ckpt_path, map_location=map_location)
    except TypeError:
        # Older PyTorch without weights_only kwarg.
        payload = torch.load(ckpt_path, map_location=map_location)
    except Exception as e:
        # PyTorch 2.6+ defaults weights_only=True for safety; Lightning/SimLingo ckpts may
        # require full pickle loading. Retry explicitly only for this trusted local file.
        msg = str(e)
        if "weights_only" in msg or "WeightsUnpickler" in msg or "UnpicklingError" in type(e).__name__:
            payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        else:
            raise
    state_dict = _extract_state_dict(payload)
    vision_sd, mlp1_sd = _select_and_strip(state_dict)
    _validate_tensor_counts(vision_sd, mlp1_sd, strict_counts=strict_counts)

    if not hasattr(model, "vision_model"):
        raise TypeError("Target model has no 'vision_model' attribute for SimLingo vision mapping")
    if not hasattr(model, "mlp1"):
        raise TypeError("Target model has no 'mlp1' attribute for SimLingo mlp1 mapping")

    # Load strictly.
    missing_v, unexpected_v = model.vision_model.load_state_dict(vision_sd, strict=True)
    missing_p, unexpected_p = model.mlp1.load_state_dict(mlp1_sd, strict=True)
    if missing_v or unexpected_v:
        raise RuntimeError(f"vision_model strict load reported missing/unexpected keys: missing={missing_v[:5]} unexpected={unexpected_v[:5]}")
    if missing_p or unexpected_p:
        raise RuntimeError(f"mlp1 strict load reported missing/unexpected keys: missing={missing_p[:5]} unexpected={unexpected_p[:5]}")

    if verify_exact:
        # Verify loaded tensors exactly against checkpoint tensors.
        target_v = dict(model.vision_model.state_dict())
        target_p = dict(model.mlp1.state_dict())
        for k, expected in vision_sd.items():
            if k not in target_v:
                raise KeyError(f"Loaded vision key missing from target model state_dict: {k}")
            _assert_exact_tensor_equal(f"vision_model.{k}", target_v[k], expected)
        for k, expected in mlp1_sd.items():
            if k not in target_p:
                raise KeyError(f"Loaded mlp1 key missing from target model state_dict: {k}")
            _assert_exact_tensor_equal(f"mlp1.{k}", target_p[k], expected)

    weights_tag = f"simlingo-visionmlp1-{ckpt_sha256[:16]}-v{len(vision_sd)}-m{len(mlp1_sd)}"
    return SimLingoWeightLoadReport(
        checkpoint_path=str(ckpt_path),
        checkpoint_sha256=ckpt_sha256,
        weights_tag=weights_tag,
        vision_tensors=len(vision_sd),
        mlp1_tensors=len(mlp1_sd),
        total_selected_tensors=len(vision_sd) + len(mlp1_sd),
    )


def load_simlingo_vision_weights(
    model: Any,
    checkpoint_path: str | Path,
    *,
    strict_counts: bool = True,
    verify_exact: bool = True,
    map_location: str | torch.device = "cpu",
) -> str:
    """Backward-compatible SimLingo loader (returns weights_tag string).

    Older Kaggle scripts call:
        weights_tag = load_simlingo_vision_weights(model, checkpoint_path)

    This wrapper preserves that API but delegates to the strict loader
    `load_simlingo_vision_weights_into_internvl(...)` and returns the
    authoritative `SimLingoWeightLoadReport.weights_tag` (no weakened checks).
    """
    report = load_simlingo_vision_weights_into_internvl(
        model,
        checkpoint_path,
        strict_counts=strict_counts,
        verify_exact=verify_exact,
        map_location=map_location,
    )
    return report.weights_tag


def make_repeat_x4_adapter(adapter: Any) -> Any:
    """Initialize Patch28ToMLP1Adapter as Repeat×4 baseline (identity-stacked) with zero bias.

    Expected adapter.proj shape: [4096, 1024], bias [4096].
    """
    _require_torch()
    if not hasattr(adapter, "proj") or not hasattr(adapter.proj, "weight"):
        raise TypeError("adapter must expose a Linear-like .proj with weight/bias")
    w = adapter.proj.weight
    if tuple(w.shape) != (4096, 1024):
        raise ValueError(f"Repeat×4 init expects adapter.proj.weight shape (4096,1024), got {tuple(w.shape)}")
    eye = torch.eye(1024, dtype=w.dtype, device=w.device)
    repeat_w = torch.cat([eye, eye, eye, eye], dim=0)
    if tuple(repeat_w.shape) != (4096, 1024):
        raise RuntimeError("Internal error building repeat×4 weight")
    with torch.no_grad():
        adapter.proj.weight.copy_(repeat_w)
        if getattr(adapter.proj, "bias", None) is not None:
            adapter.proj.bias.zero_()
    return adapter
