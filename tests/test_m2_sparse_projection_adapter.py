import pytest

torch = pytest.importorskip("torch")

from drivesplit.vision.sparse_projection_adapter import SparseProjectionAdapter


def test_sparse_projection_adapter_shape_single():
    m = SparseProjectionAdapter(in_dim=1024, out_dim=896)
    x = torch.randn(1, 3, 1024)
    y = m(x)
    assert y.shape == (1, 3, 896)
    assert torch.isfinite(y).all()


def test_sparse_projection_adapter_batched_and_variable_n():
    m = SparseProjectionAdapter()
    y1 = m(torch.randn(2, 5, 1024))
    y2 = m(torch.randn(2, 1, 1024))
    y3 = m(torch.randn(4, 17, 1024))
    assert y1.shape == (2, 5, 896)
    assert y2.shape == (2, 1, 896)
    assert y3.shape == (4, 17, 896)


def test_sparse_projection_adapter_empty_tokens_preserve_dims():
    m = SparseProjectionAdapter()
    x = torch.empty(2, 0, 1024)
    y = m(x)
    assert y.shape == (2, 0, 896)
    assert y.numel() == 0


def test_sparse_projection_adapter_invalid_rank_and_dim():
    m = SparseProjectionAdapter()
    with pytest.raises(ValueError, match="rank 3"):
        m(torch.randn(3, 1024))
    with pytest.raises(ValueError, match="last dimension"):
        m(torch.randn(1, 3, 512))
    with pytest.raises(TypeError):
        m([[1.0]])  # type: ignore[arg-type]


def test_sparse_projection_adapter_gradient_flows_to_params():
    m = SparseProjectionAdapter()
    x = torch.randn(1, 4, 1024, requires_grad=True)
    y = m(x)
    loss = y.square().mean()
    loss.backward()
    assert x.grad is not None
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_sparse_projection_adapter_dtype_device_cpu():
    m = SparseProjectionAdapter().to(dtype=torch.float16)
    x = torch.randn(1, 2, 1024, dtype=torch.float16)
    y = m(x)
    assert y.dtype == torch.float16
    assert y.device == x.device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_sparse_projection_adapter_cuda_when_available():
    device = torch.device("cuda")
    m = SparseProjectionAdapter().to(device=device)
    x = torch.randn(1, 2, 1024, device=device)
    y = m(x)
    assert y.device.type == "cuda"
    assert y.shape == (1, 2, 896)
