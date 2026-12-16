"""M2 faithful decision-head budget/config tests (torch-gated).

Covers the approved ~1.1M-parameter faithful head configuration while preserving
paper-faithful behavior and legacy-head isolation.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from drivesplit.vision.decision_head_split import SplitDecisionHeadSPLIT  # noqa: E402
from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision, SplitDecisionHead  # noqa: E402


def _count_params(module) -> int:
    return sum(p.numel() for p in module.parameters())


def test_split_head_default_backward_compatible_dimensions():
    head = SplitDecisionHeadSPLIT(embed_dim=32, num_heads=4, mlp_hidden_dim=32)
    assert head.embed_dim == 32
    assert head.attn_proj_dim == 32
    assert head.mlp_hidden_dim == 32
    # Old behavior: projections are D->D.
    assert head.q_proj.in_features == 32 and head.q_proj.out_features == 32
    assert head.attn_out.in_features == 32 and head.attn_out.out_features == 32

    parent = torch.randn(2, 3, 32)
    children = torch.randn(2, 3, 4, 32)
    out = head(parent, children)
    assert out.shape == (2, 3)
    assert torch.isfinite(out).all()
    assert ((out >= 0) & (out <= 1)).all()


def test_split_head_approved_budget_config_exact_param_count():
    # Approved target: embed_dim=1024, heads=4, attn_proj_dim=192, mlp_hidden_dim=152 => 1,099,633
    head = SplitDecisionHeadSPLIT(embed_dim=1024, num_heads=4, mlp_hidden_dim=152, attn_proj_dim=192)
    assert head.embed_dim == 1024
    assert head.num_heads == 4
    assert head.attn_proj_dim == 192
    assert head.mlp_hidden_dim == 152

    assert head.q_proj.in_features == 1024 and head.q_proj.out_features == 192
    assert head.k_proj.in_features == 1024 and head.k_proj.out_features == 192
    assert head.v_proj.in_features == 1024 and head.v_proj.out_features == 192
    assert head.attn_out.in_features == 192 and head.attn_out.out_features == 1024
    assert head.mlp[0].in_features == 2048 and head.mlp[0].out_features == 152
    assert head.mlp[2].in_features == 152 and head.mlp[2].out_features == 1

    n = _count_params(head)
    assert n == 1_099_633


def test_split_head_budget_config_shape_range_grad_and_batch():
    torch.manual_seed(0)
    head = SplitDecisionHeadSPLIT(embed_dim=64, num_heads=4, mlp_hidden_dim=24, attn_proj_dim=16)

    # Batch > 1
    parent = torch.randn(2, 5, 64, requires_grad=True)
    children = torch.randn(2, 5, 4, 64, requires_grad=True)
    out = head(parent, children)
    assert out.shape == (2, 5)
    assert torch.isfinite(out).all()
    assert ((out >= 0) & (out <= 1)).all()
    out.mean().backward()
    assert parent.grad is not None and torch.isfinite(parent.grad).all()
    assert children.grad is not None and torch.isfinite(children.grad).all()
    grads = [p.grad for p in head.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum().item() > 0 for g in grads)

    # Batch == 1
    parent1 = torch.randn(1, 3, 64)
    children1 = torch.randn(1, 3, 4, 64)
    out1 = head(parent1, children1)
    assert out1.shape == (1, 3)
    assert torch.isfinite(out1).all()
    assert ((out1 >= 0) & (out1 <= 1)).all()


def test_split_head_budget_config_masking_and_parent_independence():
    torch.manual_seed(0)
    head = SplitDecisionHeadSPLIT(embed_dim=32, num_heads=4, mlp_hidden_dim=16, attn_proj_dim=8)

    parent = torch.randn(1, 2, 32)
    children = torch.randn(1, 2, 4, 32)
    out1 = head(parent, children)

    # Change children of parent 1 only; parent 0 should remain identical.
    children2 = children.clone()
    children2[:, 1, :, :] += 5.0
    out2 = head(parent, children2)
    assert torch.allclose(out1[:, 0], out2[:, 0], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(out1[:, 1], out2[:, 1])

    # Partial mask is valid.
    mask = torch.tensor([[[True, True, False, False], [True, False, True, False]]])
    out_masked = head(parent, children, child_valid_mask=mask)
    assert out_masked.shape == (1, 2)
    assert torch.isfinite(out_masked).all()

    # All-invalid parent row is rejected.
    bad_mask = mask.clone()
    bad_mask[0, 0, :] = False
    with pytest.raises(ValueError):
        head(parent, children, child_valid_mask=bad_mask)


def test_patchifier_wires_faithful_head_dims_without_affecting_legacy_head():
    cfg = {
        "vision": {"image_size": [448, 448], "num_tiles": 2, "embed_dim": 1024},
        "patchifier": {
            "decision_head_dim": 192,
            "decision_head_heads": 4,
            "decision_head_layers": 2,
            "decision_head_split_attn_dim": 192,
            "decision_head_split_mlp_dim": 152,
            "use_pretrained_sparse_encoder": False,
            "embedding_mode": "legacy_derived_conv",
            "selection_mode": "legacy_budgeted_topk",
            "decision_head_arch": "legacy_global",
        },
    }
    model = MultiScaleSplitVision(cfg)

    # Legacy head remains unchanged.
    assert isinstance(model.decision_head, SplitDecisionHead)
    assert model.decision_head.parameter_count() == 1_126_081

    # Faithful head receives configured split dims.
    assert model.decision_head_split.embed_dim == 1024
    assert model.decision_head_split.attn_proj_dim == 192
    assert model.decision_head_split.mlp_hidden_dim == 152
    assert _count_params(model.decision_head_split) == 1_099_633
