"""AuditModel protocol and the data passed between preprocessing, generation and teacher forcing.

Key rule (handoff Section 4): interventions are applied to `Prepared`, after preprocessing,
so every intervened input goes through the identical model path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from drivesplit.causal.types import Action


@dataclass
class Prepared:
    """Model-ready input for one frame (SimLingo preprocessing already applied)."""

    frame_id: str
    pixel_values: Any  # torch.Tensor [1, 1, n_tiles, 3, 448, 448], normalised
    prompt_ids: Any  # torch.LongTensor [1, L]
    placeholder_values: List[Dict[int, np.ndarray]]  # [{<TARGET_POINT> id: array [2, 2]}]; [] in command mode
    query: str  # full prompt string fed to the tokenizer
    speed_rounded: float  # value written in the prompt ("Current speed: {speed} m/s.")
    target_points: np.ndarray  # [2, 2] ego frame (x forward, y right)
    split_mask: Optional[Any] = None
    navigation: Optional[Tuple[int, int]] = None  # (command, next_command); in the prompt only in command mode


@dataclass(frozen=True)
class Rollout:
    """Result of generate() or teacher_force()."""

    action: Action
    text: str  # commentary as decoded by SimLingo (special tokens removed)
    token_ids: Tuple[int, ...]  # commentary token ids actually fed before the action queries
    eos_reached: bool  # False when generation stopped at max_new_tokens
    n_tokens_vit: int
    n_tokens_llm: int
    split_mask: Optional[Any] = None
    extras: Dict[str, Any] = field(default_factory=dict)


class AuditModel(Protocol):
    """Interface every audited model implements (vanilla SimLingo, DriveSPLIT variants, stubs)."""

    name: str

    def prepare(self, sample: Any, *, image_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> Prepared:
        """``image_fn`` edits the cropped uint8 RGB image before resize/tiling/normalise."""
        ...

    def generate(self, prep: Prepared, *, rho: Optional[float] = None, split_mask: Any = None) -> Rollout:
        ...

    def teacher_force(
        self,
        prep: Prepared,
        commentary: Optional[str] = None,
        *,
        token_ids: Optional[Sequence[int]] = None,
        rho: Optional[float] = None,
        split_mask: Any = None,
    ) -> Rollout:
        ...
