"""End-to-end CPU test of the Phase-0 CLI with the tiny SimLingo and synthetic frames."""

from __future__ import annotations

import dataclasses

import csv
import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
pd = pytest.importorskip("pandas")
pytest.importorskip("hydra")
pytest.importorskip("pytorch_lightning")

from drivesplit.causal import run_audit  # noqa: E402
from drivesplit.causal.adapters.simlingo_adapter import SimLingoAdapter  # noqa: E402
from drivesplit.causal import labels as L  # noqa: E402
from drivesplit.causal.data import FrameRecord  # noqa: E402

from . import simlingo_fakes as F  # noqa: E402


@pytest.fixture()
def fake_fcntl(monkeypatch):
    try:
        import fcntl  # noqa: F401
    except ImportError:
        mod = types.ModuleType("fcntl")
        mod.LOCK_EX, mod.LOCK_UN = 2, 8
        mod.flock = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, "fcntl", mod)
    monkeypatch.delitem(sys.modules, "drivesplit.utils.experiment_logger", raising=False)


class TinyTileAdapter(SimLingoAdapter):
    """Uses the real prepare() path, then shrinks tiles to the tiny model's 8x8 input."""

    def prepare(self, sample):
        prep = super().prepare(sample)
        prep.pixel_values = torch.nn.functional.adaptive_avg_pool2d(
            prep.pixel_values[0, 0], (F.TILE_HW, F.TILE_HW)
        ).unsqueeze(0).unsqueeze(0)
        return prep


def _records(tmp_path: Path, n: int):
    recs = []
    for i in range(n):
        img = np.random.default_rng(i).integers(0, 256, size=(512, 1024, 3), dtype=np.uint8)
        p = tmp_path / f"{i:04d}.png"
        cv2.imwrite(str(p), img)
        recs.append(FrameRecord(
            frame_id=f"S/R/{i:04d}", scenario="S", route="R", frame=i, rgb_path=p, speed=2.0 + i,
            target_point=(10.0, 0.5), target_point_next=(20.0, -1.0), command=4, commentary="c",
            commentary_template="t", decision_lon="accel", decision_lat="straight",
        ))
    return recs


def test_cli_end_to_end(tmp_path: Path, fake_fcntl, capsys) -> None:
    model, tok = F.build_tiny_simlingo(seed=0)

    def adapter_factory(p0):
        assert p0["dtype"] == "fp32"
        return TinyTileAdapter(model, tok, F.get_conv_template, device="cpu", dtype=torch.float32,
                               num_image_tokens=F.NUM_IMAGE_TOKENS, max_new_tokens=int(p0["max_new_tokens"]),
                               route_as=p0["route_as"])

    recs = _records(tmp_path, 3)
    recs[0] = dataclasses.replace(recs[0], commentary="Speed up to follow the road.")
    log_csv = tmp_path / "log.csv"
    code = run_audit.main(
        [
            "causal.phase0.run_id=test_run", "causal.phase0.device=cpu", "causal.phase0.num_frames=2",
            "causal.phase0.max_new_tokens=6", f"causal.phase0.results_dir={tmp_path.as_posix()}",
            f"causal.phase0.log_csv={log_csv.as_posix()}",
        ],
        adapter_factory=adapter_factory,
        source_factory=lambda p0: recs[: int(p0["num_frames"])],
        lexicon_factory=lambda: L.Lexicon.from_subsentences({"accelerate": ["Speed up"]}),
    )
    df = pd.read_parquet(tmp_path / "test_run" / "frames.parquet")
    assert len(df) == 4  # 2 frames x (id, string)
    # metrics.md C.9 (decided): M5's leading-verb label of the dataset commentary; M6's kept for comparison
    assert list(df["decision_label"]) == ["accel", "accel", "unknown", "unknown"]
    assert set(df["m6_decision_lon"]) == {"accel"}
    assert set(df["reinjection"]) == {"id", "string"}
    assert (df[df["reinjection"] == "id"]["max_abs_m"] == 0.0).all()
    with log_csv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1 and rows[0]["run_id"] == "test_run" and rows[0]["member"] == "M5"
    assert "nav=command" in rows[0]["notes"]  # decided default (metrics.md C.11)
    out = capsys.readouterr().out
    assert '"id"' in out and '"string"' in out
    expected = 0 if "gate=PASS" in rows[0]["notes"] else 2
    assert code == expected


def test_cli_refuses_sampling_config(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run_audit.main(["causal.deterministic_decoding=false"], adapter_factory=lambda p0: None,
                       source_factory=lambda p0: [])
