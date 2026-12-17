import math

import pytest

torch = pytest.importorskip("torch")

from drivesplit.vision.decision_head_split import SplitDecisionHeadSPLIT


def _count_params(model):
    return sum(p.numel() for p in model.parameters())


def test_split_head_plan_1m_preset_param_count_is_about_1_1m():
    m = SplitDecisionHeadSPLIT(embed_dim=1024, num_heads=4, preset="plan_1m")
    n = _count_params(m)
    # Plan states ~1.1M. This preset is 1,049,601 params by construction for 1024/4.
    assert 900_000 <= n <= 1_300_000
    assert n == 1_049_601


def test_split_head_default_legacy_config_preserved():
    m = SplitDecisionHeadSPLIT(embed_dim=1024, num_heads=4)
    # Legacy/default remains embed_dim projections/mlp unless preset/explicit dims chosen.
    assert m.attn_proj_dim == 1024
    assert m.mlp_hidden_dim == 1024
    assert _count_params(m) == 6_297_601
