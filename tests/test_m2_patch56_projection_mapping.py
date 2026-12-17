import pytest

torch = pytest.importorskip("torch")

from drivesplit.vision.sparse_encoder import project_mixed_scale_tokens


class _Fake56Adapter(torch.nn.Module):
    """Returns deterministic per-group vectors so spatial mapping is testable."""

    def __init__(self):
        super().__init__()
        self.last = None

    def forward(self, x):
        # x: [B,N,1024]
        self.last = x.detach().clone()
        b, n, d = x.shape
        # 4 groups * 4096; encode group index in first element
        out = torch.zeros((b, n, 4, 4096), dtype=x.dtype, device=x.device)
        for g in range(4):
            out[:, :, g, 0] = float(g + 1)
            out[:, :, g, 1] = x[:, :, 0]  # carry a token signature
        return out


class _IdentityMLP1(torch.nn.Module):
    def forward(self, x):
        # x [B,M,4096] -> [B,M,896] deterministic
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
    adapter = _Fake56Adapter()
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

    assert mode == "mixed_scale_exact_14_groups_plus_mlp1"
    assert projected.shape == (1, 4, 896)
    # Output groups are iterated in row-major (oh,ow): (0,0),(0,1),(1,0),(1,1)
    # Our fake adapter marks group vector g with first element g+1.
    assert projected[0, 0, 0].item() == 1.0
    assert projected[0, 1, 0].item() == 2.0
    assert projected[0, 2, 0].item() == 3.0
    assert projected[0, 3, 0].item() == 4.0
    # token signature carried
    assert projected[0, 0, 1].item() == spatial[0, 0, 0].item()
    assert projected[0, 3, 1].item() == spatial[0, 0, 0].item()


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
