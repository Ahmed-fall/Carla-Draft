import pytest

torch = pytest.importorskip("torch")

from drivesplit.vision.simlingo_input_adapter import (  # noqa: E402
    adapt_simlingo_6d_to_tile_batch,
    restore_tile_batch_to_simlingo,
    validate_simlingo_6d_contract,
)


def _make_6d(bs=2, t=1, npatches=3, c=2, h=4, w=5):
    # Deterministic tensor where each element encodes its logical coordinates.
    x = torch.zeros(bs, t, npatches, c, h, w, dtype=torch.float32)
    for b in range(bs):
        for ti in range(t):
            for n in range(npatches):
                for ci in range(c):
                    # Unique base per (b,t,n,c); spatial dims add small offsets.
                    base = (((b * 10 + ti) * 10 + n) * 10 + ci) * 1000
                    x[b, ti, n, ci] = (
                        base
                        + torch.arange(h * w, dtype=torch.float32).reshape(h, w)
                    )
    return x


def test_adapt_valid_6d_t1_preserves_bs_np_order_and_values():
    x = _make_6d(bs=2, t=1, npatches=3, c=2, h=4, w=5)
    tiles, meta = adapt_simlingo_6d_to_tile_batch(x)

    assert tiles.shape == (2 * 1 * 3, 2, 4, 5)
    assert meta.batch_size == 2
    assert meta.time_steps == 1
    assert meta.num_tiles == 3
    assert meta.flat_batch_size == 6

    # Reference is SimLingo's verified reshape after T==1 assertion:
    # [BS,T,NP,C,H,W] -> [BS,NP,C,H,W] -> [BS*NP,C,H,W]
    ref = x.view(2, 3, 2, 4, 5).reshape(2 * 3, 2, 4, 5)
    assert torch.equal(tiles, ref)

    # Explicit ordering check: (b,n) major order.
    idx = 0
    for b in range(2):
        for n in range(3):
            assert torch.equal(tiles[idx], x[b, 0, n])
            idx += 1


def test_restore_round_trip_preserves_batch_tile_mapping():
    x = _make_6d(bs=2, t=1, npatches=4, c=1, h=2, w=2)
    tiles, meta = adapt_simlingo_6d_to_tile_batch(x)

    restored = restore_tile_batch_to_simlingo(tiles, meta)
    assert restored.shape == (2, 1, 4, 1, 2, 2)
    assert torch.equal(restored, x)

    merged = restore_tile_batch_to_simlingo(tiles, meta, merge_time_and_tiles=True)
    assert merged.shape == (2, 4, 1, 2, 2)
    assert torch.equal(merged[:, :, 0], x[:, 0])


def test_restore_rejects_wrong_flat_batch_size():
    x = _make_6d(bs=2, t=1, npatches=3, c=1, h=2, w=2)
    tiles, meta = adapt_simlingo_6d_to_tile_batch(x)
    bad = tiles[:-1]
    with pytest.raises(ValueError, match="leading dimension"):
        restore_tile_batch_to_simlingo(bad, meta)


def test_rejects_invalid_rank_and_non_tensor():
    with pytest.raises(TypeError):
        adapt_simlingo_6d_to_tile_batch([1, 2, 3])

    x5 = torch.zeros(1, 2, 3, 4, 4)
    with pytest.raises(ValueError, match="rank 6"):
        adapt_simlingo_6d_to_tile_batch(x5)

    x4 = torch.zeros(1, 3, 4, 4)
    with pytest.raises(ValueError, match="rank 6"):
        adapt_simlingo_6d_to_tile_batch(x4)


def test_rejects_unsupported_t_by_default():
    x = _make_6d(bs=1, t=2, npatches=2, c=1, h=2, w=2)
    with pytest.raises(ValueError, match="Unsupported temporal dimension"):
        adapt_simlingo_6d_to_tile_batch(x)


def test_t1_explicit_supported_and_t_gt_1_only_when_opted_in():
    x1 = _make_6d(bs=1, t=1, npatches=2, c=1, h=2, w=2)
    tiles, meta = adapt_simlingo_6d_to_tile_batch(x1, expected_t=1)
    assert tiles.shape == (2, 1, 2, 2)
    assert meta.time_steps == 1

    x2 = _make_6d(bs=1, t=2, npatches=2, c=1, h=2, w=2)
    # Explicit opt-in only; default path still rejects.
    tiles2, meta2 = adapt_simlingo_6d_to_tile_batch(x2, expected_t=1, allow_t_gt_1=True)
    assert tiles2.shape == (4, 1, 2, 2)
    assert meta2.time_steps == 2
    # Ordering remains BS,T,NP flattened.
    assert torch.equal(tiles2[0], x2[0, 0, 0])
    assert torch.equal(tiles2[1], x2[0, 0, 1])
    assert torch.equal(tiles2[2], x2[0, 1, 0])
    assert torch.equal(tiles2[3], x2[0, 1, 1])


def test_no_horizontal_tile_concatenation_semantics():
    # Horizontal concatenation would merge tile width (W dimension) and destroy NP.
    x = _make_6d(bs=1, t=1, npatches=2, c=1, h=2, w=3)
    tiles, _ = adapt_simlingo_6d_to_tile_batch(x)
    # Correct: two independent tiles, same H/W.
    assert tiles.shape == (2, 1, 2, 3)
    # Wrong semantic (forbidden): [1,1,2,6] or [2,1,2,6]
    assert tiles.shape[-1] == 3
    assert tiles.shape[-2] == 2
    assert not torch.equal(tiles[0], tiles[1])


def test_validate_contract_reports_shape_without_mutation():
    x = _make_6d(bs=2, t=1, npatches=5, c=3, h=8, w=8)
    before = x.clone()
    summary = validate_simlingo_6d_contract(x)
    assert torch.equal(x, before)
    assert summary["layout"] == "BS_T_NP_C_H_W"
    assert summary["orig_shape"] == [2, 1, 5, 3, 8, 8]
    assert summary["flat_batch_size"] == 10


def test_rejects_non_positive_dimensions():
    x = torch.zeros(1, 1, 0, 3, 4, 4)
    with pytest.raises(ValueError, match="positive"):
        adapt_simlingo_6d_to_tile_batch(x)


def test_existing_patchifier_4d_5d_paths_preserved_and_6d_still_rejected():
    # S2 adds an M2-owned adapter but must not change existing patchifier behavior.
    from drivesplit.vision.multiscale_patchifier import MultiScaleSplitVision

    m = MultiScaleSplitVision({"vision": {"image_size": [56, 56], "num_tiles": 2}})
    x4 = torch.randn(2, 3, 56, 56)
    y4 = m._prepare_image(x4)
    assert y4.shape == (2, 3, 56, 56)

    x5 = torch.randn(2, 2, 3, 56, 56)
    y5 = m._prepare_image(x5)
    # Existing 5D behavior: horizontal concatenation of tiles (legacy path).
    assert y5.shape == (2, 3, 56, 112)

    x6 = torch.randn(2, 1, 2, 3, 56, 56)
    with pytest.raises(ValueError, match="images must be \\[B,C,H,W\\] or \\[B,T,C,H,W\\]"):
        m._prepare_image(x6)
