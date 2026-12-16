"""Opt-in smoke test on the released SimLingo checkpoint and synthetic input tiles."""

from types import SimpleNamespace

import pytest
import torch

from drivesplit.calibration.adapters import build_m4_adapter
from drivesplit.calibration.command_audit import audit_frame
from drivesplit.causal.determinism import deterministic_mode
from drivesplit.causal.run_audit import _default_adapter
from drivesplit.config import load_config


@pytest.fixture(scope="module")
def checkpoint_adapter():
    cfg = load_config()
    return _default_adapter({**cfg["causal"]["phase0"], "max_new_tokens": 8}), cfg


@pytest.mark.gpu
@pytest.mark.parametrize(("method", "tokens"), [("apt+logbias", 257), ("tome+logbias", 256)])
def test_logbias_command_audit(checkpoint_adapter, method, tokens):
    base, cfg = checkpoint_adapter
    adapter = build_m4_adapter(method, base, 0.5, cfg)
    tiles = torch.randn(base.n_tiles, 3, 448, 448, generator=torch.Generator().manual_seed(0))
    record = SimpleNamespace(frame_id="smoke", scenario="synthetic", speed=10.0, target_point=(10.0, 0.0),
                             target_point_next=(10.0, 0.0), command=1, next_command=4)
    adapter.inner.prepare = lambda rec: adapter.prepare_tiles(
        rec.frame_id, tiles, speed=rec.speed, target_point=rec.target_point, target_point_next=rec.target_point_next,
        command=rec.command, next_command=rec.next_command)
    with deterministic_mode(42):
        rows = audit_frame(adapter, record, ref_action=None, cfg=cfg, capture=True)
    assert len(rows) == 5
    assert rows[0]["skip_reason"] is None
    assert 0 < rows[0]["attn_cmd"] + rows[0]["attn_img"] <= 1
    assert rows[0]["n_tokens_llm"] == tokens
    assert rows[0]["max_area_k"] > 1
