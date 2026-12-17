"""Token-budget arithmetic shared by every method (docs/DECISIONS.md D5c, D5d). Pure Python.

SimLingo feeds the LLM 512 image tokens (2 tiles x 256). SPLIT-style merging replaces a 2 x 2 block of
LLM tokens by one token, so a merge removes 3 tokens and the reachable budgets are 512 - 3m for
m = 0 .. 128 merged blocks. rho always means LLM image tokens / 512.

ViT side: one LLM token covers 2 x 2 ViT patches (pixel shuffle) and each tile adds one CLS token.
``n_tokens_vit`` is what the ViT actually processed: 2050 for vanilla and every method that reduces
tokens after the ViT, ``vit_tokens(n_llm)`` for pre-ViT methods.
"""

from __future__ import annotations

FULL_LLM_TOKENS = 512
N_BLOCKS = 128  # 2 x 2 blocks of LLM tokens (56 px regions) in two tiles
N_TILES = 2
VIT_PATCHES_PER_LLM_TOKEN = 4
VIT_TOKENS_PER_TILE = (448 // 14) ** 2 + 1  # 1024 patches + CLS
RHO_TOL = 1.5 / FULL_LLM_TOKENS + 1e-6  # half a merge step: the worst |realised - target| on the lattice


def merge_count(full_tokens: int, n_blocks: int, rho: float) -> int:
    """Number of 2x2 blocks to merge so that full - 3m is closest to rho * full."""
    if not 0.0 < rho <= 1.0:
        raise ValueError(f"rho must be in (0, 1], got {rho}")
    min_rho = (full_tokens - 3 * n_blocks) / full_tokens
    if rho < min_rho - 1e-9:
        raise ValueError(f"rho={rho} below what 2x2 merging can reach ({min_rho:.3f})")
    m = int(round((full_tokens - rho * full_tokens) / 3.0))
    return max(0, min(n_blocks, m))


def n_llm_tokens(rho: float, full_tokens: int = FULL_LLM_TOKENS, n_blocks: int = N_BLOCKS) -> int:
    """LLM image tokens left after merging to the lattice point nearest ``rho``."""
    return full_tokens - 3 * merge_count(full_tokens, n_blocks, rho)


def realized_rho(rho: float, full_tokens: int = FULL_LLM_TOKENS, n_blocks: int = N_BLOCKS) -> float:
    return n_llm_tokens(rho, full_tokens, n_blocks) / full_tokens


def vit_tokens(n_llm: int, n_tiles: int = N_TILES) -> int:
    """ViT tokens behind ``n_llm`` LLM tokens when the split happens before the ViT (CLS included)."""
    return VIT_PATCHES_PER_LLM_TOKEN * n_llm + n_tiles
