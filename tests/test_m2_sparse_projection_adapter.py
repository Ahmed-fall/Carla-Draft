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


def test_patch28_to_mlp1_adapter_shape_single():
    from drivesplit.vision.sparse_projection_adapter import Patch28ToMLP1Adapter

    m = Patch28ToMLP1Adapter(in_dim=1024, out_dim=4096)
    x = torch.randn(1, 256, 1024)
    y = m(x)
    assert y.shape == (1, 256, 4096)
    assert torch.isfinite(y).all()


def test_patch28_to_mlp1_adapter_batched_and_empty():
    from drivesplit.vision.sparse_projection_adapter import Patch28ToMLP1Adapter

    m = Patch28ToMLP1Adapter()
    y1 = m(torch.randn(2, 256, 1024))
    y2 = m(torch.randn(2, 1, 1024))
    y_empty = m(torch.empty(3, 0, 1024))
    assert y1.shape == (2, 256, 4096)
    assert y2.shape == (2, 1, 4096)
    assert y_empty.shape == (3, 0, 4096)
    assert y_empty.numel() == 0


def test_patch28_to_mlp1_adapter_invalid_inputs():
    from drivesplit.vision.sparse_projection_adapter import Patch28ToMLP1Adapter

    m = Patch28ToMLP1Adapter()
    with pytest.raises(ValueError, match="rank 3"):
        m(torch.randn(256, 1024))
    with pytest.raises(ValueError, match="last dimension"):
        m(torch.randn(1, 256, 896))
    with pytest.raises(TypeError):
        m("bad")  # type: ignore[arg-type]


def test_patch28_to_mlp1_adapter_gradient_and_param_count():
    from drivesplit.vision.sparse_projection_adapter import Patch28ToMLP1Adapter

    m = Patch28ToMLP1Adapter(in_dim=1024, out_dim=4096)
    n_params = sum(p.numel() for p in m.parameters())
    assert n_params == 1024 * 4096 + 4096
    x = torch.randn(1, 8, 1024, requires_grad=True)
    y = m(x)
    loss = y.square().mean()
    loss.backward()
    assert x.grad is not None
    grads = [p.grad for p in m.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)


def test_patch28_to_mlp1_adapter_dtype_device_cpu():
    from drivesplit.vision.sparse_projection_adapter import Patch28ToMLP1Adapter

    m = Patch28ToMLP1Adapter().to(dtype=torch.float16)
    x = torch.randn(1, 4, 1024, dtype=torch.float16)
    y = m(x)
    assert y.dtype == torch.float16
    assert y.device == x.device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_patch28_to_mlp1_adapter_cuda_when_available():
    from drivesplit.vision.sparse_projection_adapter import Patch28ToMLP1Adapter

    device = torch.device("cuda")
    m = Patch28ToMLP1Adapter().to(device=device)
    x = torch.randn(1, 4, 1024, device=device)
    y = m(x)
    assert y.device.type == "cuda"
    assert y.shape == (1, 4, 4096)
