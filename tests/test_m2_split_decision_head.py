import pytest

torch = pytest.importorskip("torch")

from drivesplit.vision.decision_head_split import SplitDecisionHeadSPLIT  # noqa: E402


def test_split_head_shape_and_range():
    head = SplitDecisionHeadSPLIT(embed_dim=32, num_heads=4, mlp_hidden_dim=32)
    parent = torch.randn(2, 5, 32)
    children = torch.randn(2, 5, 4, 32)
    p = head(parent, children)
    assert p.shape == (2, 5)
    assert torch.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()


def test_split_head_parent_child_ownership_no_cross_parent_mixing():
    torch.manual_seed(0)
    head = SplitDecisionHeadSPLIT(embed_dim=16, num_heads=4, mlp_hidden_dim=16)
    parent = torch.randn(1, 2, 16)
    children = torch.randn(1, 2, 4, 16)
    out1 = head(parent, children)

    # Change children of parent 1 only; parent 0 output should remain identical.
    children2 = children.clone()
    children2[:, 1, :, :] += 5.0
    out2 = head(parent, children2)
    assert torch.allclose(out1[:, 0], out2[:, 0], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(out1[:, 1], out2[:, 1])


def test_split_head_masking_invalid_children():
    torch.manual_seed(0)
    head = SplitDecisionHeadSPLIT(embed_dim=16, num_heads=4, mlp_hidden_dim=16)
    parent = torch.randn(1, 3, 16)
    children = torch.randn(1, 3, 4, 16)
    mask = torch.tensor([[[True, True, False, False], [True, True, True, True], [True, False, False, False]]])
    out = head(parent, children, child_valid_mask=mask)
    assert out.shape == (1, 3)
    assert torch.isfinite(out).all()

    # All-invalid parent should raise (explicit, no NaN softmax).
    bad_mask = mask.clone()
    bad_mask[0, 0, :] = False
    with pytest.raises(ValueError):
        head(parent, children, child_valid_mask=bad_mask)


def test_split_head_gradients_flow():
    torch.manual_seed(0)
    head = SplitDecisionHeadSPLIT(embed_dim=16, num_heads=4, mlp_hidden_dim=16)
    parent = torch.randn(2, 4, 16, requires_grad=True)
    children = torch.randn(2, 4, 4, 16, requires_grad=True)
    out = head(parent, children)
    loss = out.mean()
    loss.backward()
    assert parent.grad is not None and torch.isfinite(parent.grad).all()
    assert children.grad is not None and torch.isfinite(children.grad).all()
    grads = [p.grad for p in head.parameters() if p.requires_grad]
    assert grads and all(g is not None for g in grads)
    assert any(g.abs().sum().item() > 0 for g in grads)


def test_split_head_baseline_independent_of_driving_context_extension():
    head = SplitDecisionHeadSPLIT(embed_dim=16, num_heads=4, mlp_hidden_dim=16, use_driving_context=False)
    parent = torch.randn(1, 2, 16)
    children = torch.randn(1, 2, 4, 16)
    # Baseline forward takes no context args and has no context projection.
    out = head(parent, children)
    assert out.shape == (1, 2)
    assert not hasattr(head, "context_proj") or head.context_proj is None

    # Optional extension path is separate and disabled by default.
    head_ctx = SplitDecisionHeadSPLIT(embed_dim=16, num_heads=4, mlp_hidden_dim=16, use_driving_context=True, context_dim=3)
    with pytest.raises(ValueError):
        head_ctx(parent, children)  # context required when enabled
    out_ctx = head_ctx(parent, children, context=torch.randn(1, 3))
    assert out_ctx.shape == (1, 2)
