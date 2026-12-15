"""CMD_SWAP (updated project plan; metrics.md C.11): swap the navigation command in the prompt.

SimLingo reads the command only as prompt text in ``route_as="command"`` mode ("Command: go left
at the next intersection in 23 meter then follow the road."). The swap rebuilds the prompt with
``adapter.prepare_tiles`` on the same tiles, speed and target points, with a different command;
the next command stays the frame's own, and SimLingo's phrasing rules then apply unchanged.

Swap rule: junction-level commands (1 left, 2 right, 3 straight, 4 follow the road) swap to one
of the other three, lane changes (5, 6) to the other one; the choice is drawn from the frame's
seeded generator. In target-point mode the command is not in the prompt, so the op is not
applicable there.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Tuple

import numpy as np

from drivesplit.causal.adapters.base import Prepared
from drivesplit.causal.text import NotApplicable

ROAD_COMMANDS = (1, 2, 3, 4)
LANE_COMMANDS = (5, 6)
JUNCTION_COMMANDS = (1, 2, 3)  # the frame's own command is a turn / straight at an intersection


def swap_candidates(command: int) -> Tuple[int, ...]:
    c = int(command)
    for group in (ROAD_COMMANDS, LANE_COMMANDS):
        if c in group:
            return tuple(x for x in group if x != c)
    raise ValueError(f"unknown navigation command {command!r}")


def pick_command(command: int, rng: np.random.Generator) -> int:
    cands = swap_candidates(command)
    return int(cands[int(rng.integers(len(cands)))])


def swap_command(adapter: Any, prep: Prepared, new_command: int) -> Prepared:
    if getattr(adapter, "route_as", "target_point") != "command":
        raise NotApplicable("route_as=target_point: the command is not in the prompt")
    if prep.navigation is None:
        raise NotApplicable("frame has no navigation command")
    if int(new_command) == prep.navigation[0]:
        raise ValueError("the swapped command is the same as the frame's")
    out = adapter.prepare_tiles(
        prep.frame_id, prep.pixel_values[0, 0], speed=prep.speed_rounded,
        target_point=prep.target_points[0], target_point_next=prep.target_points[1],
        command=int(new_command), next_command=prep.navigation[1],
    )
    return dataclasses.replace(out, split_mask=prep.split_mask)


def random_command_swap(adapter: Any, prep: Prepared, rng: np.random.Generator) -> Tuple[Prepared, int]:
    """Pick the swapped command with ``rng`` and rebuild; NotApplicable as in ``swap_command``."""
    if getattr(adapter, "route_as", "target_point") != "command":
        raise NotApplicable("route_as=target_point: the command is not in the prompt")
    if prep.navigation is None:
        raise NotApplicable("frame has no navigation command")
    new = pick_command(prep.navigation[0], rng)
    return swap_command(adapter, prep, new), new
