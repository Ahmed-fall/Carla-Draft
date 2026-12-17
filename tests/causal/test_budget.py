"""drivesplit/budget.py: the single source of the token-budget lattice (docs/DECISIONS.md D5c, D5d)."""

from __future__ import annotations

import subprocess
import sys

import pytest

from drivesplit import budget as B


@pytest.mark.parametrize("rho, n_llm", [(1.0, 512), (0.85, 434), (0.70, 359), (0.50, 257), (0.35, 179), (0.25, 128)])
def test_llm_tokens_on_the_eval_grid(rho, n_llm):
    assert B.n_llm_tokens(rho) == n_llm
    assert B.realized_rho(rho) == pytest.approx(n_llm / 512)
    assert abs(B.realized_rho(rho) - rho) <= B.RHO_TOL


@pytest.mark.parametrize("rho", [0.0, -0.1, 1.01, 0.2])
def test_unreachable_budgets_raise(rho):
    with pytest.raises(ValueError):
        B.merge_count(512, 128, rho)


def test_vit_tokens_include_one_cls_per_tile():
    assert B.VIT_TOKENS_PER_TILE == 1025
    assert B.vit_tokens(512) == 2050  # dense, and every post-ViT method
    assert [B.vit_tokens(n) for n in (359, 257, 179)] == [1438, 1030, 718]  # pre-ViT methods (D1)


def test_random_split_reexports_the_same_function():
    pytest.importorskip("torch")
    from drivesplit.causal.adapters import random_split as RS

    assert RS.merge_count is B.merge_count


def test_budget_module_does_not_import_torch_or_numpy():
    code = ("import sys, importlib.util as u; s = u.spec_from_file_location('b', sys.argv[1]); "
            "m = u.module_from_spec(s); s.loader.exec_module(m); "
            "assert not {'torch', 'numpy'} & set(sys.modules)")
    subprocess.run([sys.executable, "-c", code, B.__file__], check=True)
