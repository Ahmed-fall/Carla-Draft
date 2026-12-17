import math

import pytest

torch = pytest.importorskip("torch")

from drivesplit.vision.decision_head_split import SplitDecisionHeadSPLIT


def _count_params(model):
    return sum(p.numel() for p in model.parameters())


def test_split_head_plan_1m_preset_param_count_is_about_1_1m():
    m = SplitDecisionHeadSPLIT(embed_dim=1024, num_heads=4, preset="plan_1m")
    # Independent module breakdown (D=1024, attn_proj=160, mlp_in=2048, mlp_hidden=192):
    # q/k/v: 1024*160+160 = 164000 each; attn_out: 160*1024+1024 = 164864 (bias=out_dim)
    # mlp.0: 2048*192+192 = 393408; mlp.2: 192*1+1 = 193; total = 1,050,465
    assert sum(p.numel() for p in m.q_proj.parameters()) == 164000
    assert sum(p.numel() for p in m.k_proj.parameters()) == 164000
    assert sum(p.numel() for p in m.v_proj.parameters()) == 164000
    assert sum(p.numel() for p in m.attn_out.parameters()) == 164864
    assert sum(p.numel() for p in m.policy_mlp[0].parameters()) == 393408
    assert sum(p.numel() for p in m.policy_mlp[2].parameters()) == 193
    n = _count_params(m)
    assert 900_000 <= n <= 1_300_000
    assert n == 1_050_465


def test_split_head_default_legacy_config_preserved():
    m = SplitDecisionHeadSPLIT(embed_dim=1024, num_heads=4)
    # Legacy/default remains embed_dim projections/mlp unless preset/explicit dims chosen.
    assert m.attn_proj_dim == 1024
    assert m.mlp_hidden_dim == 1024
    assert _count_params(m) == 6_297_601
