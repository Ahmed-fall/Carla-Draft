"""CMD_SWAP (updated plan, metrics.md C.11): swap the navigation command in the prompt."""

from __future__ import annotations

import numpy as np
import pytest

from drivesplit.causal import command as C
from drivesplit.causal import text as T


def test_candidates_stay_in_the_command_family():
    assert C.swap_candidates(1) == (2, 3, 4)
    assert C.swap_candidates(4) == (1, 2, 3)
    assert C.swap_candidates(5) == (6,)
    with pytest.raises(ValueError, match="command"):
        C.swap_candidates(9)


def test_pick_is_seeded_and_never_the_original():
    picks = {C.pick_command(4, np.random.default_rng([42, i])) for i in range(40)}
    assert picks == {1, 2, 3}
    a = C.pick_command(1, np.random.default_rng([42, 7]))
    assert a == C.pick_command(1, np.random.default_rng([42, 7])) and a != 1


torch = pytest.importorskip("torch")
pytest.importorskip("hydra")
pytest.importorskip("pytorch_lightning")


@pytest.fixture(scope="module")
def adapters():
    from drivesplit.causal.adapters.simlingo_adapter import SimLingoAdapter

    from . import simlingo_fakes as F

    model, tok = F.build_tiny_simlingo(seed=0)
    kw = dict(device="cpu", dtype=torch.float32, num_image_tokens=F.NUM_IMAGE_TOKENS, max_new_tokens=6)
    tiles = torch.zeros(F.N_TILES, 3, F.TILE_HW, F.TILE_HW)
    return (SimLingoAdapter(model, tok, F.get_conv_template, route_as="command", **kw),
            SimLingoAdapter(model, tok, F.get_conv_template, **kw), tiles)


def test_swap_command_rebuilds_the_prompt(adapters):
    ad, _, tiles = adapters
    prep = ad.prepare_tiles("f", tiles, speed=5.0, target_point=(20.4, 0.0), target_point_next=(40.0, 0.0),
                            command=4, next_command=4)
    prep.split_mask = "m"
    out = C.swap_command(ad, prep, 1)
    assert out.navigation == (1, 4) and out.split_mask == "m"
    assert "Current speed: 5.0 m/s. Command: go left at the next intersection in 20 meter then follow the road." \
        in out.query
    assert out.pixel_values is prep.pixel_values or torch.equal(out.pixel_values, prep.pixel_values)
    with pytest.raises(ValueError, match="same"):
        C.swap_command(ad, prep, 4)


def test_swap_command_not_applicable_in_target_point_mode(adapters):
    _, tp_ad, tiles = adapters
    prep = tp_ad.prepare_tiles("f", tiles, speed=5.0, target_point=(20.0, 0.0), target_point_next=(40.0, 0.0),
                               command=4, next_command=4)
    with pytest.raises(T.NotApplicable, match="target_point"):
        C.swap_command(tp_ad, prep, 1)
