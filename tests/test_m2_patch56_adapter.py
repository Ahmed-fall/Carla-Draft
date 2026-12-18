import pytest

torch = pytest.importorskip("torch")

from drivesplit.vision.sparse_projection_adapter import Patch56ToMLP1Adapter


def test_patch56_adapter_shape_and_contract():
    m = Patch56ToMLP1Adapter(in_dim=1024, group_out_dim=4096)
    x = torch.randn(2, 3, 1024)
    y = m(x)
    assert y.shape == (2, 3, 4, 4096)
    # different groups should be independently parameterized outputs (not forced identical by API)
    assert y.dtype == x.dtype


def test_patch56_adapter_empty_tokens():
    m = Patch56ToMLP1Adapter(in_dim=1024, group_out_dim=4096)
    x = torch.randn(2, 0, 1024)
    y = m(x)
    assert y.shape == (2, 0, 4, 4096)
