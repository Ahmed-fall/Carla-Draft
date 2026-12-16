"""Contract v2 navigation input (drivesplit.interfaces.NavInput, docs/DECISIONS.md D3)."""

from __future__ import annotations

import math
import warnings

import pytest

torch = pytest.importorskip("torch")

from drivesplit.config import load_config  # noqa: E402
from drivesplit.interfaces import NUM_NAV_COMMANDS, NavInput, NavigationCommand, as_nav_input  # noqa: E402
from drivesplit.registry import build_vision_module  # noqa: E402


def test_build_matches_simlingo_prompt_distance_and_defaults():
    # SimLingo writes int(np.linalg.norm(target_point)) metres (agent_simlingo.py L490-491).
    nav = NavInput.build(torch.tensor([[[3.0, 4.0], [9.0, 9.0]], [[10.9, 0.0], [20.0, 1.0]]]),
                         torch.tensor([NavigationCommand.LEFT, NavigationCommand.LANE_FOLLOW]))
    assert nav.dist_to_command_m.tolist() == [5, 10]
    assert nav.next_command.tolist() == nav.command.tolist() == [1, 4]
    assert nav.route_as == "target_point" and nav.target_points.shape == (2, 2, 2)


def test_build_single_point_is_reused_as_next_and_command_defaults_to_void():
    nav = NavInput.build(torch.tensor([[12.0, -5.0]]))
    assert nav.target_points.tolist() == [[[12.0, -5.0], [12.0, -5.0]]]
    assert nav.command.tolist() == [int(NavigationCommand.VOID)]
    assert nav.dist_to_command_m.tolist() == [int(math.hypot(12.0, -5.0))]


@pytest.mark.parametrize("kwargs, match", [
    ({"route_as": "map"}, "route_as"),
    ({"command": torch.tensor([NUM_NAV_COMMANDS])}, "RoadOption"),
    ({"command": torch.tensor([1, 2])}, "command"),
])
def test_build_rejects_bad_fields(kwargs, match):
    with pytest.raises(ValueError, match=match):
        NavInput.build(torch.tensor([[[10.0, 0.0]]]), **kwargs)


def test_as_nav_input_staged_migration():
    nav = NavInput.build(torch.tensor([[[10.0, 0.0]], [[5.0, 1.0]]]), torch.tensor([1, 2]))
    assert as_nav_input(nav, 2) is nav
    with pytest.raises(ValueError, match="batch"):
        as_nav_input(nav, 3)
    with pytest.raises(TypeError, match="ambiguous"):
        as_nav_input(torch.tensor([1, 2]), 2)
    with pytest.raises(TypeError, match="NavInput"):
        as_nav_input(None, 2)
    with pytest.warns(FutureWarning, match="FU-3"):
        converted = as_nav_input(torch.tensor([[[10.0, 0.0]], [[5.0, 1.0]]]), 2)
    assert converted.command.tolist() == [0, 0] and converted.dist_to_command_m.tolist() == [10, 5]


def test_modules_receive_a_validated_nav_input():
    cfg = load_config(overrides=["vision.method=vanilla", "vision.embed_dim=16", "vision.base_num_tokens=128"])
    mod = build_vision_module(cfg)
    images = torch.randn(2, 2, 3, 224, 224)
    nav = NavInput.build(torch.tensor([[[10.0, 0.0]], [[5.0, 1.0]]]), torch.tensor([3, 3]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a proper NavInput raises no migration warning
        mod(images, None, nav, rho=1.0)
        mod(images, None, nav=nav, rho=1.0)
    with pytest.raises(TypeError):
        mod(images, None, rho=1.0)
