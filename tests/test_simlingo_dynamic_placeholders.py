import pytest
import torch

from drivesplit.integration.simlingo_hooks import (
    assert_visual_placeholder_alignment,
    compact_image_placeholders,
)


def test_compacts_each_sample_and_rebuilds_masks_and_positions():
    image = 99
    ids = torch.tensor([[1, image, image, image, 2, 3], [4, image, image, image, image, 5]])
    result = compact_image_placeholders(ids, image_token_id=image, visual_token_counts=[2, 4], pad_token_id=0)
    assert result.input_ids.tolist() == [[1, image, image, 2, 3, 0], [4, image, image, image, image, 5]]
    assert result.attention_mask.tolist() == [[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]]
    assert result.position_ids.tolist() == [[0, 1, 2, 3, 4, 0], [0, 1, 2, 3, 4, 5]]
    assert result.lengths == (5, 6)
    assert result.removed_placeholders == (1, 0)


def test_rejects_visual_tokens_without_placeholders():
    with pytest.raises(ValueError, match="smaller than projected visual tokens.*sample 0"):
        compact_image_placeholders(torch.tensor([[1, 99, 2]]), image_token_id=99, visual_token_counts=[2])


def test_alignment_gate_is_exact():
    ids = torch.tensor([[7, 99, 99, 8]])
    assert_visual_placeholder_alignment(ids, image_token_id=99, visual_token_counts=[2])
    with pytest.raises(ValueError, match="sample 0"):
        assert_visual_placeholder_alignment(ids, image_token_id=99, visual_token_counts=[1])

