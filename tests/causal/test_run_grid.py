"""End-to-end CPU test of the grid CLI with the tiny SimLingo and synthetic frames."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pd = pytest.importorskip("pandas")
pytest.importorskip("hydra")
pytest.importorskip("pytorch_lightning")

from drivesplit.causal import labels as L  # noqa: E402
from drivesplit.causal import run_grid  # noqa: E402
from drivesplit.causal import text as T  # noqa: E402
from drivesplit.causal.adapters.random_split import RandomSplitAdapter  # noqa: E402

from . import simlingo_fakes as F  # noqa: E402
from .test_run_audit import _records, fake_fcntl  # noqa: E402,F401
from .test_run_phase1 import SUB, TinyTileAdapter  # noqa: E402


class TinyRandomSplit(RandomSplitAdapter):
    def prepare(self, sample, *, image_fn=None):
        prep = super().prepare(sample, image_fn=image_fn)
        tiles = torch.nn.functional.adaptive_avg_pool2d(prep.pixel_values[0, 0], (F.TILE_HW, F.TILE_HW))
        prep.pixel_values = tiles.unsqueeze(0).unsqueeze(0)
        return prep


def _cell_adapter(base, cell):
    if cell.model == "vanilla":
        return base
    return TinyRandomSplit.from_adapter(base, rho=cell.rho, seed=cell.seed)


def _main(tmp_path, recs, model, tok, *extra, cell_factory=_cell_adapter):
    return run_grid.main(
        ["causal.grid.grid_id=g1", "causal.phase0.device=cpu", "causal.grid.num_frames=2",
         "causal.phase0.max_new_tokens=6", f"causal.phase0.results_dir={tmp_path.as_posix()}",
         f"causal.phase0.log_csv={(tmp_path / 'log.csv').as_posix()}",
         "causal.grid.models=vanilla,random_split", "causal.grid.rhos=0.6", "causal.grid.seeds=42",
         "causal.grid.conditions=clean,DARK", "causal.grid.mask_modes=mask_held,mask_free",
         "causal.grid.ops=SELF,DELETE,CAM_BLANK", "causal.grid.donor_rule=null",
         "causal.grid.bootstrap_resamples=0", *extra],
        adapter_factory=lambda p: TinyTileAdapter(model, tok, F.get_conv_template, device="cpu",
                                                  dtype=torch.float32, num_image_tokens=F.NUM_IMAGE_TOKENS,
                                                  max_new_tokens=int(p["max_new_tokens"]),
                                                  route_as=p.get("route_as") or "target_point"),
        cell_adapter_factory=cell_factory,
        source_factory=lambda p: recs[: int(p["num_frames"])],
        pool_factory=lambda p: recs,
        lexicon_factory=lambda: L.Lexicon.from_subsentences(SUB),
        bank_factory=lambda: T.TemplateBank({}),
    )


def test_grid_end_to_end(tmp_path: Path, fake_fcntl) -> None:
    model, tok = F.build_tiny_simlingo(seed=0)
    recs = _records(tmp_path, 3)
    assert _main(tmp_path, recs, model, tok) == 0
    gdir = tmp_path / "g1"
    van = pd.read_parquet(gdir / "vanilla_rho1_s42" / "frames.parquet")
    rs = pd.read_parquet(gdir / "random_split_rho0.6_s42" / "frames.parquet")
    # vanilla: 2 frames x 2 conditions x mask "none" x (SELF, DELETE, CAM_BLANK held+regen) = 16 rows
    assert len(van) == 2 * 2 * 4 and set(van["mask_mode"]) == {"none"}
    assert set(van["condition"]) == {"clean", "DARK"} and (van["rho_llm_realized"] == 1.0).all()
    # random split: two mask modes, realized rho 5/8 of the tiny model's 8 image tokens
    assert len(rs) == 2 * 2 * 2 * 4 and set(rs["mask_mode"]) == {"mask_held", "mask_free"}
    assert (rs["rho_vit_realized"] == 1.0).all()  # random split merges after the ViT (D5d)
    assert (rs["rho_target"] == 0.6).all() and rs["rho_llm_realized"].tolist() == pytest.approx([5 / 8] * len(rs))
    # clean x mask_held vs mask_free differ only where the image changes (CAM_BLANK)
    sel = (rs["condition"] == "clean") & (rs["intervention"] == "SELF")
    a = rs[sel].sort_values(["frame_id", "mask_mode"])
    assert a.groupby("frame_id")["ade_p"].nunique().eq(1).all()
    g = pd.read_csv(gdir / "grid_summary.csv")
    assert set(g["cell_id"]) == {"vanilla_rho1_s42", "random_split_rho0.6_s42"}
    assert set(zip(g["condition"], g["mask_mode"])) >= {("clean", "none"), ("DARK", "mask_free")}
    s = json.loads((gdir / "random_split_rho0.6_s42" / "summary.json").read_text())
    assert set(s["summaries"]) == {"clean/mask_held", "clean/mask_free", "DARK/mask_held", "DARK/mask_free"}
    meta = json.loads((gdir / "grid_meta.json").read_text())
    assert meta["cells"] == ["vanilla_rho1_s42", "random_split_rho0.6_s42"]
    import csv as _csv

    with (tmp_path / "log.csv").open(newline="", encoding="utf-8") as fh:
        logged = list(_csv.DictReader(fh))
    assert len(logged) == 2 + 4  # one row per cell x condition x mask_mode
    assert {float(r["rho"]) for r in logged} == {1.0, 0.6}


def test_grid_resumes_and_skips_finished_cells(tmp_path: Path, fake_fcntl) -> None:
    model, tok = F.build_tiny_simlingo(seed=0)
    recs = _records(tmp_path, 3)
    calls = []

    def crash_in_split(base, cell):
        calls.append(cell.cell_id)
        if cell.model == "random_split":
            raise RuntimeError("boom")
        return base

    with pytest.raises(RuntimeError, match="boom"):
        _main(tmp_path, recs, model, tok, cell_factory=crash_in_split)
    assert (tmp_path / "g1" / "vanilla_rho1_s42" / "frames.parquet").exists()
    calls.clear()
    assert _main(tmp_path, recs, model, tok, cell_factory=lambda b, c: (calls.append(c.cell_id), _cell_adapter(b, c))[1]) == 0
    assert calls == ["random_split_rho0.6_s42"]  # the finished vanilla cell is not rerun
    g = pd.read_csv(tmp_path / "g1" / "grid_summary.csv")
    assert set(g["cell_id"]) == {"vanilla_rho1_s42", "random_split_rho0.6_s42"}


def test_rebuilt_summary_keeps_the_commit_of_the_frames(tmp_path: Path, fake_fcntl, monkeypatch) -> None:
    """A crash between frames.parquet and summary.json: the rebuild logs the commit that made the frames."""
    import csv as _csv

    from drivesplit.utils import git_info

    model, tok = F.build_tiny_simlingo(seed=0)
    recs = _records(tmp_path, 3)
    only = ("causal.grid.models=vanilla", "causal.grid.conditions=clean")
    monkeypatch.setattr(git_info, "get_git_commit", lambda *a, **k: "aaaa")
    assert _main(tmp_path, recs, model, tok, *only) == 0
    (tmp_path / "g1" / "vanilla_rho1_s42" / "summary.json").unlink()
    (tmp_path / "log.csv").unlink()
    monkeypatch.setattr(git_info, "get_git_commit", lambda *a, **k: "bbbb")
    assert _main(tmp_path, recs, model, tok, *only, cell_factory=lambda b, c: pytest.fail("inference repeated")) == 0
    s = json.loads((tmp_path / "g1" / "vanilla_rho1_s42" / "summary.json").read_text())
    assert s["git_commit"] == "aaaa"
    with (tmp_path / "log.csv").open(newline="", encoding="utf-8") as fh:
        assert {r["git_commit"] for r in _csv.DictReader(fh)} == {"aaaa"}


def test_follow_road_records_that_overlap_the_sample_are_dropped() -> None:
    """--m4 chains the sample and the follow-road CSV: a frame in both must be audited (and pooled) once."""
    from types import SimpleNamespace as NS

    sample = [NS(frame_id="a"), NS(frame_id="b")]
    road = [NS(frame_id="b"), NS(frame_id="c"), NS(frame_id="c")]
    got = list(run_grid.unique_records(sample + road))
    assert [r.frame_id for r in got] == ["a", "b", "c"]
    assert got[1] is sample[1]  # the sample copy wins
