"""Regression coverage for Log-Bias, action capture and the resumable M4 grid."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from drivesplit.calibration import run_m4
from drivesplit.calibration.adapters import build_m4_adapter
from drivesplit.calibration.attention import (
    attention_modules,
    capture_attention,
    key_bias,
)
from drivesplit.calibration.command_audit import audit_frame, command_span
from drivesplit.causal.adapters.simlingo_adapter import SimLingoAdapter
from drivesplit.config import load_config
from tests.calibration.test_adapters import F, _tiles
from tests.causal.test_run_audit import _records


@pytest.fixture(scope="module")
def tiny():
    return F.build_tiny_simlingo(seed=0)


def record(i):
    return SimpleNamespace(frame_id=f"frame-{i}", scenario="fake", speed=10., command=1 + i % 3,
                           next_command=4, target_point=(10., 0.), target_point_next=(10., 0.))


def _prepare(adapter, rec):
    return adapter.prepare_tiles(rec.frame_id, _tiles(), speed=rec.speed, target_point=rec.target_point,
                                 target_point_next=rec.target_point_next, command=rec.command,
                                 next_command=rec.next_command)


class TinyAdapter(SimLingoAdapter):
    def prepare(self, rec, *, image_fn=None):
        return _prepare(self, rec)


def base_adapter(tiny):
    model, tok = tiny
    return TinyAdapter(model, tok, F.get_conv_template, device="cpu", num_image_tokens=8,
                       max_new_tokens=2, route_as="command")


def test_logbias_changes_apt_and_captures_action(tiny):
    base = base_adapter(tiny)
    cfg = load_config()
    biased = build_m4_adapter("apt+logbias", base, 0.5, cfg)
    biased.inner.prepare = lambda rec: _prepare(biased, rec)
    a = biased.inner.generate(_prepare(biased, record(0))).action
    b = biased.generate(_prepare(biased, record(0))).action
    assert (a.q_p != b.q_p).any()
    rows = audit_frame(biased, record(0), ref_action=b, cfg=cfg, capture=True)
    assert len(rows) == 5
    assert rows[0]["ade_p"] == 0
    assert rows[0]["d_feas_m"] == 21.25
    assert rows[1]["oracle_sep_m"] == pytest.approx(9.193954)
    assert 0 < rows[0]["attn_cmd"] + rows[0]["attn_img"] <= 1
    assert len(json.loads(rows[0]["attn_cmd_by_layer"])) == 2
    assert command_span([1, 2, 9, 9, 7], [1, 2, 8, 7]) == (2, 4)


def test_bias_preserves_causality_and_removes_hooks(tiny):
    model, _ = tiny
    layer = attention_modules(model)[0]
    before = len(layer._forward_pre_hooks)
    hidden = torch.zeros(1, 3, 32)
    with pytest.raises(RuntimeError, match="simulated"), key_bias(model, lambda: torch.tensor([0.0, 1.0])):
        hook = list(layer._forward_pre_hooks.values())[-1]
        _, updated = hook(layer, (), {"hidden_states": hidden})
        mask = updated["attention_mask"][0, 0]
        assert mask[0, 1] < -1e20
        assert mask[2, 1] == 1.0
        raise RuntimeError("simulated")
    assert len(layer._forward_pre_hooks) == before


def test_sdpa_zero_bias_and_one_capture():
    from transformers import Qwen2Config, Qwen2Model

    config = Qwen2Config(vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa")
    lm = Qwen2Model(config).eval()
    model = SimpleNamespace(language_model=lm)
    prompt = torch.ones((1, 4), dtype=torch.long)
    with torch.no_grad():
        baseline = lm(prompt).last_hidden_state
        with key_bias(model, lambda: torch.zeros(4)):
            assert torch.equal(lm(prompt).last_hidden_state, baseline)
        with capture_attention(model) as recorder:
            recorder.arm()
            lm(prompt)
            saved = list(recorder.weights)
            lm(prompt)
            assert len(recorder.weights) == len(saved) == 2
            for weights in saved:
                assert not weights.triu(1).any()
                torch.testing.assert_close(weights.sum(dim=-1), torch.ones(1, 4, 4))


def test_resume_and_report(tiny, tmp_path, monkeypatch):
    from scripts.m4_report import COLUMNS, generate_report

    base = base_adapter(tiny)
    default_build = run_m4.build_m4_adapter

    def build(*args, **kwargs):
        adapter = default_build(*args, **kwargs)
        adapter.prepare = lambda rec: _prepare(adapter, rec)
        return adapter

    monkeypatch.setattr(run_m4, "build_m4_adapter", build)
    args = ["calibration.audit.methods=[vanilla, apt]", "calibration.audit.rhos=[0.5]",
            "calibration.audit.run_id=test", "calibration.audit.flush_every=1",
            "calibration.audit.bootstrap_resamples=10", "calibration.audit.capture_attention=false",
            f"causal.phase0.results_dir={tmp_path.as_posix()}",
            f"causal.phase0.log_csv={(tmp_path / 'log.csv').as_posix()}"]
    records = [record(i) for i in range(3)]
    options = {"adapter_factory": lambda p: base, "source_factory": lambda p: records}
    audit = run_m4.audit_frame
    calls = []

    def fail_once(adapter, rec, **kw):
        calls.append(rec.frame_id)
        if rec.frame_id == "frame-1":
            raise RuntimeError("interrupted")
        return audit(adapter, rec, **kw)

    monkeypatch.setattr(run_m4, "audit_frame", fail_once)
    with pytest.raises(RuntimeError, match="interrupted"):
        run_m4.main(args, **options)
    assert calls == ["frame-0", "frame-1"]
    monkeypatch.setattr(run_m4, "audit_frame", audit)
    assert run_m4.main(args, **options) == 0
    assert run_m4.main(args, **options) == 0
    with pytest.raises(ValueError, match="other settings"):
        run_m4.main([*args, "calibration.audit.rhos=[0.7]"], **options)

    run = tmp_path / "test"
    assert len(pd.read_parquet(run / "vanilla_rho1_s42" / "frames.parquet")) == 15
    assert len(pd.read_csv(tmp_path / "log.csv")) == 2
    rows = generate_report(run)
    assert len(rows) == 2
    assert tuple(pd.read_csv(run / "report/offline_table.csv").columns) == COLUMNS
    assert len(list((run / "report").glob("*.png"))) == 5


def test_m4_cis_uses_m5_grid(tiny, tmp_path, monkeypatch):
    from drivesplit.causal import run_grid
    from drivesplit.causal.adapters import simlingo_adapter

    recs = [replace(r, route=f"R{i}", command=i + 1, speed=float(i * 6), next_command=4)
            for i, r in enumerate(_records(tmp_path, 3))]
    monkeypatch.setattr(simlingo_adapter, "tile_image", lambda rgb: _tiles(int(rgb.mean())))
    args = ["--m4", "calibration.audit.methods=[vanilla, apt]", "calibration.audit.rhos=[0.5]",
            "calibration.audit.bootstrap_resamples=0", "causal.grid_m4.grid_id=m4_test",
            f"causal.phase0.results_dir={tmp_path.as_posix()}",
            f"causal.phase0.log_csv={(tmp_path / 'log.csv').as_posix()}"]
    assert run_grid.main(args, adapter_factory=lambda p: base_adapter(tiny),
                         source_factory=lambda p: recs, pool_factory=lambda p: recs) == 0
    grid = pd.read_csv(tmp_path / "m4_test" / "grid_summary.csv")
    cis = grid[grid["metric"].eq("cis")]
    assert set(cis["model"]) == {"vanilla", "apt"}
