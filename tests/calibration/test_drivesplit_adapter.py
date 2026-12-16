"""Exercise the Phase 2 handoff using a deterministic synthetic SPLIT backend."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from drivesplit.calibration import run_m4
from drivesplit.calibration.adapters import SplitEncoding, build_m4_adapter
from drivesplit.calibration.reduction import merge_blocks
from drivesplit.causal import labels, phase1, text
from drivesplit.causal.adapters import simlingo_adapter
from drivesplit.causal.adapters.random_split import merge_count
from drivesplit.config import load_config
from tests.calibration.test_adapters import F, _tiles
from tests.calibration.test_offline_audit import _prepare, base_adapter, record
from tests.causal.test_run_audit import _records


class FakeSplit:
    def __init__(self, base):
        self.encoder = base.model.vision_model.image_encoder.model
        self.calls = []

    def select_mask(self, tiles, *, speed, target_points, command, rho, frame_id, seed, salt):
        self.calls.append(command)
        count = merge_count(8, 2, rho)
        mask = np.arange(2) < count
        return np.roll(mask, int(command == 2))

    def encode(self, tiles, merge_mask):
        reduction = merge_blocks(self.encoder.extract_feature(tiles), merge_mask)
        return SplitEncoding(reduction.tokens, reduction.area_k, 4 * len(reduction.tokens))


def fake_factory(*, base, cfg, checkpoint_path):
    assert checkpoint_path.read_bytes() == b"synthetic"
    return FakeSplit(base)


@pytest.fixture(scope="module")
def base():
    return base_adapter(F.build_tiny_simlingo(seed=0))


def test_dense_gate_calls_backend_and_detects_incompatible_weights(base, monkeypatch):
    monkeypatch.setattr(simlingo_adapter, "tile_image", lambda rgb: _tiles())
    backend = FakeSplit(base)
    dense = build_m4_adapter("drivesplit", base, 1., load_config(), split_backend=backend)
    expected = base.generate(_prepare(base, record(0)))
    actual = dense.generate(_prepare(dense, record(0)))
    np.testing.assert_array_equal(actual.action.q_p, expected.action.q_p)
    assert backend.calls == [1] and not actual.split_mask.any()

    encode = backend.encode

    def shifted(*args):
        output = encode(*args)
        return replace(output, tokens=output.tokens + 1.0)

    monkeypatch.setattr(backend, "encode", shifted)
    monkeypatch.setattr(type(dense), "prepare", lambda self, rec: _prepare(self, rec))
    with pytest.raises(ValueError, match="dense reference"):
        run_m4.check_dense_split(base, "drivesplit", backend, record(0), load_config(), 42)


def test_route_only_and_m5_held_free_masks(base, monkeypatch, tmp_path):
    monkeypatch.setattr(simlingo_adapter, "tile_image", lambda rgb: _tiles())
    cfg = load_config()
    backend = FakeSplit(base)
    route = build_m4_adapter("split_route_only", base, 0.5, cfg, split_backend=backend)
    route.generate(_prepare(route, record(0)))
    assert backend.calls == [None]

    drive = build_m4_adapter("drivesplit+logbias", base, 0.5, cfg, split_backend=backend)
    rec = replace(_records(tmp_path, 1)[0], command=1)
    opts = {"ops": ["CMD_SWAP"], "seed": 42, "lexicon": labels.load_lexicon(), "bank": text.TemplateBank({})}
    backend.calls.clear()
    held = phase1.run_phase1_frame(drive, rec, mask_mode="mask_held", **opts)
    assert backend.calls == [1]
    assert held.gen.split_mask.tolist() == [True, False]
    backend.calls.clear()
    free = phase1.run_phase1_frame(drive, rec, mask_mode="mask_free", **opts)
    assert backend.calls == [1, free.outcomes[0].command_to]
    assert backend.calls[-1] != 1
    assert free.gen.n_tokens_llm == 5


def test_final_cli_loads_backend_and_runs_three_seeds(base, monkeypatch, tmp_path):
    monkeypatch.setattr(simlingo_adapter, "tile_image", lambda rgb: _tiles())
    checkpoint = tmp_path / "split.pt"
    checkpoint.write_bytes(b"synthetic")
    recs = [replace(_records(tmp_path, 1)[0], command=1)]
    baseline = tmp_path / "phase1"
    baseline.mkdir()
    (baseline / "summary.json").write_text(json.dumps({"cells": [
        {"method": "apt", "rho_target": 0.5, "ade_p": 0.05, "csi": 0.25},
        {"method": "lofi", "rho_target": 0.5, "ade_p": 0.05, "csi": 0.15},
    ]}), encoding="utf-8")
    result = run_m4.main(
        ["--final", "--baseline-run", str(baseline), f"vision.checkpoint_path={checkpoint.as_posix()}",
         f"calibration.final.split_backend_factory={__name__}:fake_factory",
         "calibration.final.rhos=[0.5]", "calibration.audit.run_id=final",
         "calibration.audit.bootstrap_resamples=0", "calibration.audit.capture_attention=false",
         f"causal.phase0.results_dir={tmp_path.as_posix()}",
         f"causal.phase0.log_csv={(tmp_path / 'log.csv').as_posix()}"],
        adapter_factory=lambda p: base, source_factory=lambda p: recs)
    assert result == 0
    summary = json.loads((tmp_path / "final" / "summary.json").read_text(encoding="utf-8"))
    assert summary["phase"] == "phase2" and summary["best_baseline"] == "apt"
    rows = pd.DataFrame(summary["cells"])
    assert set(rows["method"]) == {"vanilla", "apt", "split_route_only", "drivesplit", "drivesplit+logbias"}
    assert set(rows[rows.method.eq("drivesplit")]["seed"]) == {42, 43, 44}
    assert len(rows) == 11


def test_final_cis_cli_exports_integrated_cells(base, monkeypatch, tmp_path):
    from drivesplit.causal import run_grid

    monkeypatch.setattr(simlingo_adapter, "tile_image", lambda rgb: _tiles(int(rgb.mean())))
    checkpoint = tmp_path / "split.pt"
    checkpoint.write_bytes(b"synthetic")
    recs = [replace(r, route=f"R{i}", command=i + 1, speed=float(i * 6), next_command=4)
            for i, r in enumerate(_records(tmp_path, 2))]
    args = ["--m4", "--final", "calibration.final.methods=[vanilla, drivesplit]",
            "calibration.final.rhos=[0.5]", "calibration.audit.seeds=[42]",
            "causal.grid_m4.grid_id=final_cis", "causal.grid_m4.mask_modes=[mask_held,mask_free]",
            "calibration.audit.bootstrap_resamples=0", f"vision.checkpoint_path={checkpoint.as_posix()}",
            f"calibration.final.split_backend_factory={__name__}:fake_factory",
            f"causal.phase0.results_dir={tmp_path.as_posix()}",
            f"causal.phase0.log_csv={(tmp_path / 'log.csv').as_posix()}"]
    kwargs = {"source_factory": lambda p: recs, "pool_factory": lambda p: recs}
    assert run_grid.main(args, adapter_factory=lambda p: base, **kwargs) == 0
    path = tmp_path / "final_cis" / "drivesplit_rho0.5_s42"
    rows = pd.read_parquet(path / "frames.parquet")
    assert set(rows["mask_mode"]) == {"none", "mask_held", "mask_free"}
    assert rows["n_tokens_llm"].eq(5).all()
    (path / "summary.json").unlink()
    assert run_grid.main(args, adapter_factory=lambda p: pytest.fail("Repeated inference"), **kwargs) == 0
    assert (path / "summary.json").exists()
    assert len(pd.read_csv(tmp_path / "log.csv")) == 4
