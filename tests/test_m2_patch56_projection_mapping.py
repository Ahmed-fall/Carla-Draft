import pytest

torch = pytest.importorskip("torch")

from drivesplit.vision.sparse_encoder import project_mixed_scale_tokens


class _Fake56Adapter(torch.nn.Module):
    """Deterministic per-group vectors for spatial mapping tests.

    Contract matches Patch56ToMLP1Adapter / project_mixed_scale_tokens:
    returns [B,N,4,D*4] (pre-MLP1 group vectors, one per 2x2 output group).
    """

    def __init__(self, group_dim=None):
        super().__init__()
        self.group_dim = group_dim
        self.last = None

    def forward(self, x):
        # x: [B,N,D]
        self.last = x.detach().clone()
        b, n, d = x.shape
        gd = int(d * 4) if self.group_dim is None else int(self.group_dim)
        # 4 groups * gd; encode group index in first element, token signature in second.
        out = torch.zeros((b, n, 4, gd), dtype=x.dtype, device=x.device)
        for g in range(4):
            out[:, :, g, 0] = float(g + 1)
            out[:, :, g, 1] = x[:, :, 0]  # carry a token signature
        return out


class _IdentityMLP1(torch.nn.Module):
    """Test double: [B,M,group_dim] -> [B,M,896], copies leading dims."""

    def forward(self, x):
        b, m, d = x.shape
        y = torch.zeros((b, m, 896), dtype=x.dtype, device=x.device)
        y[:, :, : min(d, 896)] = x[:, :, : min(d, 896)]
        return y


def test_patch56_projection_maps_to_four_output_groups_in_row_major_order():
    # 4x4 fine grid (one 56px token covering whole grid) => 2x2 output groups = 4 outputs.
    B, N, D = 1, 1, 8
    spatial = torch.arange(B * N * D, dtype=torch.float32).reshape(B, N, D)
    area_k = torch.tensor([[16]])
    token_patch_size = torch.tensor([[56]])
    token_row = torch.tensor([[0]])
    token_col = torch.tensor([[0]])
    token_height = torch.tensor([[4]])
    token_width = torch.tensor([[4]])
    adapter = _Fake56Adapter()  # returns 4 groups of dim D*4 = 32
    projected, mode = project_mixed_scale_tokens(
        spatial_tokens=spatial,
        area_k=area_k,
        token_patch_size=token_patch_size,
        token_row=token_row,
        token_col=token_col,
        token_height=token_height,
        token_width=token_width,
        grid_hw=(4, 4),
        mlp1=_IdentityMLP1(),
        patch28_adapter=None,
        patch56_adapter=adapter,
    )

    # patch28_adapter is None and 56 path is a learned/non-equivalent coarse projection.
    assert mode == "mixed_scale_uniform_coarse_expand_plus_mlp1_non_equivalent_coarse"
    assert projected.shape == (1, 4, 896)
    # Adapter received the expected token and produced D*4 group dim (contract check).
    assert adapter.last is not None and tuple(adapter.last.shape) == (1, 1, 8)
    # Output groups are iterated in row-major (oh,ow): (0,0),(0,1),(1,0),(1,1)
    # Fake adapter marks group vector g with first element g+1.
    assert projected[0, 0, 0].item() == 1.0
    assert projected[0, 1, 0].item() == 2.0
    assert projected[0, 2, 0].item() == 3.0
    assert projected[0, 3, 0].item() == 4.0
    # token signature carried into every group
    for g in range(4):
        assert projected[0, g, 1].item() == spatial[0, 0, 0].item()


def test_patch56_projection_real_like_dim_contract_1024_to_4096_groups():
    # Real-like contract: token D=1024 => pre-MLP1 group dim D*4=4096.
    B, N, D = 1, 1, 1024
    spatial = torch.zeros((B, N, D), dtype=torch.float32)
    spatial[0, 0, 0] = 7.0
    adapter = _Fake56Adapter(group_dim=4096)
    projected, mode = project_mixed_scale_tokens(
        spatial_tokens=spatial,
        area_k=torch.tensor([[16]]),
        token_patch_size=torch.tensor([[56]]),
        token_row=torch.tensor([[0]]),
        token_col=torch.tensor([[0]]),
        token_height=torch.tensor([[4]]),
        token_width=torch.tensor([[4]]),
        grid_hw=(4, 4),
        mlp1=_IdentityMLP1(),
        patch28_adapter=None,
        patch56_adapter=adapter,
    )
    assert mode == "mixed_scale_uniform_coarse_expand_plus_mlp1_non_equivalent_coarse"
    assert projected.shape == (1, 4, 896)
    assert adapter.last is not None and tuple(adapter.last.shape) == (1, 1, 1024)
    # row-major group ordering preserved with real-like dims
    assert projected[0, 0, 0].item() == 1.0
    assert projected[0, 1, 0].item() == 2.0
    assert projected[0, 2, 0].item() == 3.0
    assert projected[0, 3, 0].item() == 4.0
    for g in range(4):
        assert projected[0, g, 1].item() == 7.0


def test_patch56_rejected_without_adapter_in_mixed_mode():
    spatial = torch.randn(1, 1, 8)
    with pytest.raises(ValueError, match="56px token is unsupported"):
        project_mixed_scale_tokens(
            spatial_tokens=spatial,
            area_k=torch.tensor([[16]]),
            token_patch_size=torch.tensor([[56]]),
            token_row=torch.tensor([[0]]),
            token_col=torch.tensor([[0]]),
            token_height=torch.tensor([[4]]),
            token_width=torch.tensor([[4]]),
            grid_hw=(4, 4),
            mlp1=_IdentityMLP1(),
            patch28_adapter=object(),  # mixed-adapter mode active
            patch56_adapter=None,
        )
