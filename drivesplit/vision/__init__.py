"""Member 2: Multi-Scale Patchifier and Pre-ViT SPLIT Integration."""

from drivesplit.vision.dense_internvit_reference import (
    DenseInternViTReference,
    DenseReferenceOutput,
    flatten_tiles,
    unflatten_tiles,
)
from drivesplit.vision.multiscale_embeddings import (
    InternViTMultiScalePatchEmbedder,
    MultiScaleEmbeddingOutput,
    build_multiscale_embedder_from_vision_model,
    resample_patch_embed_conv,
)
from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision, SplitDecisionHead
from drivesplit.vision.sparse_projection_adapter import Patch28ToMLP1Adapter, SparseProjectionAdapter
from drivesplit.vision.vanilla import VanillaSimLingoVision

__all__ = [
    "DenseInternViTReference",
    "DenseReferenceOutput",
    "flatten_tiles",
    "unflatten_tiles",
    "InternViTMultiScalePatchEmbedder",
    "MultiScaleEmbeddingOutput",
    "build_multiscale_embedder_from_vision_model",
    "resample_patch_embed_conv",
    "MultiScaleSplitVision",
    "SplitDecisionHead",
    "Patch28ToMLP1Adapter",
    "SparseProjectionAdapter",
    "VanillaSimLingoVision",
]
