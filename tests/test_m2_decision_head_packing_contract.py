import pytest

torch = pytest.importorskip("torch")

from drivesplit.vision.multiscale_patchifier import (  # noqa: E402
    SplitDecisionHead,
    pack_variable_length_tokens,
)


def test_split_decision_head_param_count_and_gradient_flow():
    head = SplitDecisionHead(in_dim=1024, head_dim=192, num_heads=4, num_layers=2, ff_mult=2)
    n = head.parameter_count()
    assert 1_000_000 <= n <= 1_200_000
    # Static formula from code comment: in_proj 196,800 + cond_mlp 37,824 + decoder(2 layers) 891,264 + out_head 193 = 1,126,081
    assert n == 1_126_081

    x = torch.randn(2, 8, 1024, requires_grad=True)
    v_ego = torch.tensor([10.0, 5.0])
    corridor = torch.rand(2, 8)
    scores = head(x, rho=0.7, v_ego=v_ego, corridor_mask=corridor)
    assert scores.shape == (2, 8)
    assert torch.isfinite(scores).all()
    assert (scores >= 0).all() and (scores <= 1).all()

    loss = scores.mean()
    loss.backward()
    # Gradients flow to head params and to input tokens.
    assert x.grad is not None and torch.isfinite(x.grad).all()
    grads = [p.grad for p in head.parameters() if p.requires_grad]
    assert grads and all(g is not None for g in grads)
    assert any(g.abs().sum().item() > 0 for g in grads)


def test_pack_variable_length_tokens_contract_dtype_device_and_order():
    t0 = torch.randn(2, 4)
    t1 = torch.randn(3, 4)
    a0 = torch.tensor([1, 1])
    a1 = torch.tensor([4, 4, 1])
    ps0 = torch.tensor([14, 14]); ps1 = torch.tensor([28, 28, 14])
    row0 = torch.tensor([0, 1]); row1 = torch.tensor([0, 2, 4])
    col0 = torch.tensor([0, 1]); col1 = torch.tensor([0, 2, 4])
    h0 = torch.tensor([1, 1]); h1 = torch.tensor([2, 2, 1])
    w0 = torch.tensor([1, 1]); w1 = torch.tensor([2, 2, 1])

    packed = pack_variable_length_tokens([t0, t1], [a0, a1], [ps0, ps1], [row0, row1], [col0, col1], [h0, h1], [w0, w1])
    assert packed.tokens.shape == (5, 4)
    assert packed.area_k.dtype == torch.long
    assert packed.cu_seqlens.dtype == torch.int32
    assert packed.cu_seqlens.device == packed.tokens.device
    assert packed.cu_seqlens.tolist() == [0, 2, 5]
    assert packed.max_seqlen == 3
    assert packed.sample_lengths == (2, 3)
    # order preserved
    assert torch.equal(packed.tokens[:2], t0)
    assert torch.equal(packed.tokens[2:], t1)
    assert packed.token_patch_size.tolist() == [14, 14, 28, 28, 14]
    assert packed.token_row.tolist() == [0, 1, 0, 2, 4]