"""Runtime visual-feature bridge used by the external SimLingo patch."""
from __future__ import annotations

from typing import Any

import torch

from drivesplit.vision.dense_internvit_reference import DenseInternViTReference


def extract_simlingo_visual_features(image_encoder: Any, pixel_values: torch.Tensor, *, mode: str, rho: float) -> torch.Tensor:
    """Return [tiles,tokens,896] features for the pinned SimLingo encoder.

    Vanilla is deliberately delegated to the original model method. Dense-14
    uses the explicit original-module decomposition. Adaptive mode uses M2's
    pretrained InternViT sparse path with Patch56 disabled; mixed 14/28
    projection is an untrained structural adapter and is labelled as such in
    the returned encoder diagnostics by the caller.
    """
    mode = str(mode).strip().lower()
    if mode == "vanilla":
        return image_encoder.model.extract_feature(pixel_values)
    if mode in {"dense14", "dense14_m2"}:
        reference = DenseInternViTReference.from_internvl_chat_model(image_encoder.model)
        output = reference.forward_tiles(pixel_values, require_mlp1=True)
        if output.projected_tokens is None or int(output.projected_tokens.shape[-1]) != 896:
            raise RuntimeError(f"Dense-14 projection must produce 896-d tokens, got {getattr(output.projected_tokens, 'shape', None)}")
        return output.projected_tokens
    if mode not in {"adaptive", "adaptive_m2"}:
        raise ValueError(f"Unsupported DriveSPLIT vision mode: {mode!r}")
    from drivesplit.vision.multiscale_embeddings import build_multiscale_embedder_from_vision_model
    from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision

    if not (0.0 < float(rho) <= 1.0):
        raise ValueError(f"adaptive rho must be in (0,1], got {rho}")
    if getattr(image_encoder, "_drivesplit_patchifier", None) is None:
        model = image_encoder.model
        cfg = {
            "vision": {"base_num_tokens": 256, "embed_dim": int(model.vision_model.config.hidden_size)},
            "patchifier": {
                "embedding_mode": "pretrained_internvit_multiscale",
                "use_pretrained_sparse_encoder": True,
                "return_projected_tokens": True,
                "selection_mode": "faithful_budgeted_quadtree",
                "decision_head_arch": "split_faithful",
                "allow_patch56": False,
                "use_patch28_mixed_scale_adapter": True,
                "pack_variable_length": False,
            },
        }
        image_encoder._drivesplit_patchifier = MultiScaleSplitVision(
            cfg=cfg,
            embedder=build_multiscale_embedder_from_vision_model(model.vision_model),
            pretrained_vision_model=model.vision_model,
            pretrained_mlp1=model.mlp1,
        ).to(device=pixel_values.device, dtype=pixel_values.dtype)
    patchifier = image_encoder._drivesplit_patchifier
    nav = __import__("drivesplit.interfaces", fromlist=["NavInput"]).NavInput.build(
        torch.tensor([[[15.0, 0.0], [30.0, 0.0]]], device=pixel_values.device)
    )
    outputs = []
    for tile in pixel_values:
        result = patchifier(tile.unsqueeze(0), None, nav, rho=float(rho))
        tokens = result.tokens if hasattr(result, "tokens") else result[0]
        if tokens.ndim != 3 or int(tokens.shape[-1]) != 896:
            raise RuntimeError(f"Adaptive projection must produce [1,N,896], got {tuple(tokens.shape)}")
        if bool((result.aux_timing.get("token_patch_size") == 56).any() if hasattr(result.aux_timing.get("token_patch_size"), "any") else False):
            raise RuntimeError("Restricted adaptive mode produced unsupported Patch56 tokens")
        outputs.append(tokens[0])
    lengths = {int(x.shape[0]) for x in outputs}
    if len(lengths) != 1:
        raise RuntimeError("SimLingo batch requires equal adaptive token counts; use batch size 1 or bucket by count")
    return torch.stack(outputs, dim=0)

