"""End-to-end CPU test of the Phase-1 CLI with the tiny SimLingo and synthetic frames."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pd = pytest.importorskip("pandas")
pytest.importorskip("hydra")
pytest.importorskip("pytorch_lightning")

from drivesplit.causal import labels as L  # noqa: E402
from drivesplit.causal import run_phase1  # noqa: E402
from drivesplit.causal import text as T  # noqa: E402
from drivesplit.causal.adapters.simlingo_adapter import SimLingoAdapter  # noqa: E402

from . import simlingo_fakes as F  # noqa: E402
from .test_run_audit import _records, fake_fcntl  # noqa: E402,F401


class TinyTileAdapter(SimLingoAdapter):
    def prepare(self, sample, *, image_fn=None):
        prep = super().prepare(sample, image_fn=image_fn)
        prep.pixel_values = torch.nn.functional.adaptive_avg_pool2d(
            prep.pixel_values[0, 0], (F.TILE_HW, F.TILE_HW)
        ).unsqueeze(0).unsqueeze(0)
        return prep


SUB = {"accelerate": ["Accelerate", "Speed up"], "decelerate": ["Decelerate"]}


def _main(tmp_path, recs, model, tok, *extra):
    return run_phase1.main(
        ["causal.phase1.run_id=p1", "causal.phase0.device=cpu", "causal.phase1.num_frames=2",
         "causal.phase0.max_new_tokens=6", f"causal.phase0.results_dir={tmp_path.as_posix()}", *extra],
        adapter_factory=lambda p: TinyTileAdapter(model, tok, F.get_conv_template, device="cpu",
                                                  dtype=torch.float32, num_image_tokens=F.NUM_IMAGE_TOKENS,
                                                  max_new_tokens=int(p["max_new_tokens"])),
        source_factory=lambda p: recs[: int(p["num_frames"])],
        lexicon_factory=lambda: L.Lexicon.from_subsentences(SUB),
        bank_factory=lambda: T.TemplateBank({}),
    )


def test_cli_end_to_end(tmp_path: Path, fake_fcntl) -> None:
    model, tok = F.build_tiny_simlingo(seed=0)
    recs = _records(tmp_path, 3)
    assert _main(tmp_path, recs, model, tok) == 0
    df = pd.read_parquet(tmp_path / "p1" / "frames.parquet")
    assert df["frame_id"].nunique() == 2
    assert len(df) == 2 * 11
    assert set(df["intervention"]) == {"SELF", "PARAPHRASE", "NEGATE", "DELETE", "CAM_BLANK",
                                       "NOISE_30", "NOISE_50", "FOG_0.3", "FOG_0.7", "DARK"}
    # the tiny model's text has no decision sentence: PARAPHRASE / NEGATE are skipped, DELETE is not
    assert df[df["intervention"] == "NEGATE"]["skipped"].notna().all()
    assert df[df["intervention"] == "DELETE"]["ade_p"].notna().all()
    # SELF is the string-level injection residual: CPU fp32 tiny model -> tiny
    assert (df[df["intervention"] == "SELF"]["ade_p"] < 1e-3).all()
    # corruptions change the input
    assert (df[df["intervention"] == "DARK"]["ade_p"] > 0).all()
    s = json.loads((tmp_path / "p1" / "summary.json").read_text())
    assert s["n_frames"] == 2 and s["ops"][0] == "SELF"
    assert "ms__ade_p" in s and "CAM_BLANK/regen" in s["medians"]


def test_cli_ops_subset_and_blocked(tmp_path: Path, fake_fcntl) -> None:
    model, tok = F.build_tiny_simlingo(seed=0)
    recs = _records(tmp_path, 1)
    assert _main(tmp_path, recs, model, tok, "causal.phase1.ops=SELF,DELETE") == 0
    df = pd.read_parquet(tmp_path / "p1" / "frames.parquet")
    assert set(df["intervention"]) == {"SELF", "DELETE"}
    with pytest.raises(ValueError, match="blocked"):
        _main(tmp_path, recs, model, tok, "causal.phase1.run_id=p2", "causal.phase1.ops=SWAP")
