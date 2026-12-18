"""Exercise team entry points with the pinned manifest and synthetic extracted files."""

import csv
import gzip
import json
import tarfile
from pathlib import Path

import pandas as pd
import pytest
import torch

from drivesplit.calibration.junctions import sample_junction_frames
from drivesplit.causal.adapters import simlingo_adapter
from drivesplit.causal.data import Phase0FrameSource, extract_frames
from drivesplit.interfaces import NavInput
from drivesplit.offline_data import archive_member
from drivesplit.profiling.dataloader import build_offline_dataloader
from drivesplit.profiling.reporting.integration import action_drift, load

INDEX = Path(__file__).resolve().parents[1] / "data/index/m6"


def test_pinned_pilot_schema_and_native_distance(tmp_path):
    path = INDEX / "m6_junction_20.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        rgb = tmp_path / archive_member(row, "image_path")
        metadata = tmp_path / archive_member(row, "metadata_path")
        rgb.parent.mkdir(parents=True, exist_ok=True)
        rgb.write_bytes(b"synthetic RGB fixture")
        metadata.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(metadata, "wt") as handle:
            json.dump(dict(speed=2.123456, command=int(row["command"]), next_command=4,
                           target_point=[99.0, 0.0], target_point_next=[100.0, 0.0]), handle)

    records = list(Phase0FrameSource(path, tmp_path, require_commentary=False))
    assert [r.frame_id for r in records] == [row["sample_id"] for row in rows]
    assert len({r.route for r in records}) == 18
    assert records[0].junction_distance_m == float(rows[0]["junction_distance"])
    assert records[0].target_point[0] == 99
    assert records[0].speed == 2.123456
    with pytest.raises(FileNotFoundError, match="commentary"):
        Phase0FrameSource(path, tmp_path)[0]

    frames, counts = sample_junction_frames(path, [0, 5, 10, 15, 20], 20, 42)
    assert len(frames) == 20
    assert len(counts) == 12 and (counts.taken > 0).all()


def test_extractor_and_loader_use_same_m6_paths(tmp_path, monkeypatch):
    index = (INDEX / "m6_junction_20.csv").read_text().splitlines()
    manifest = tmp_path / "pilot.csv"
    manifest.write_text("\n".join(index[:2]) + "\n")
    row = next(csv.DictReader(index[:2]))
    staged = tmp_path / "staged"
    rgb = staged / archive_member(row, "image_path")
    metadata = staged / archive_member(row, "metadata_path")
    rgb.parent.mkdir(parents=True)
    metadata.parent.mkdir(parents=True)
    rgb.touch()
    with gzip.open(metadata, "wt") as handle:
        json.dump(dict(speed=2.123456, command=1, next_command=4, target_point=[4, 3],
                       target_point_next=[8, 6]), handle)
    archives = tmp_path / "archives"
    archives.mkdir()
    with tarfile.open(archives / row["source_shard"], "w:gz") as archive:
        for path in (rgb, metadata):
            archive.add(path, arcname=path.relative_to(staged).as_posix())
    extracted = tmp_path / "extracted"
    result = extract_frames(manifest, archives, extracted, include_commentary=False)
    assert result["extracted"] == 2 and not result["missing"]
    monkeypatch.setattr(simlingo_adapter, "load_rgb_cropped", lambda path: path)
    monkeypatch.setattr(simlingo_adapter, "tile_image", lambda path: torch.zeros(2, 3, 8, 8))
    cfg = {"paths": {"offline_data_dir": str(extracted), "offline_manifest": str(manifest)},
           "profiling": {"num_workers": 0, "batch_size": 1}}
    batch = next(iter(build_offline_dataloader(cfg)))
    nav = NavInput.build(batch["target_points"], batch["command"], next_command=batch["next_command"])
    assert batch["sample_id"] == [row["sample_id"]]
    assert batch["images"].shape == (1, 2, 3, 8, 8)
    assert nav.command.item() == 1 and nav.next_command.item() == 4
    assert nav.dist_to_command_m.item() == 5
    assert torch.isnan(batch["gt_speed_waypoints"]).all()
    assert not batch["has_gt_speed_waypoints"].item()


def test_archived_predictions_pair_by_frame():
    cache = load(INDEX / "vanilla_profile_100.jsonl")
    manifest = pd.read_csv(INDEX / "manifest_profile_100.csv", dtype={"frame_id": str})
    drift = action_drift(cache, cache.iloc[::-1])
    assert set(drift.sample_id) == set(manifest.sample_id)
    assert len(drift) == 100 and drift.route_id.nunique() == 69
    assert drift.filter(regex="_m$").eq(0.0).all().all()


def test_legacy_relabel_keeps_original_and_uses_leading_verb(tmp_path):
    from drivesplit.causal.labels import Lexicon
    from scripts.m6_relabel_legacy_index import relabel

    source, output = tmp_path / "legacy.csv", tmp_path / "corrected.csv"
    source.write_text("commentary,decision_lon\nAccelerate because cars are stopped.,stop\n")
    lexicon = Lexicon.from_subsentences({"accelerate": ["Accelerate"], "stop_now": ["Stop"]})
    report = relabel(source, output, lexicon)
    row = next(csv.DictReader(output.read_text().splitlines()))
    assert row["decision_lon"] == "accel" and row["decision_lon_original"] == "stop"
    assert report["changed"] == 1
    with pytest.raises(FileExistsError):
        relabel(source, source, lexicon)


def test_m4_export_keeps_only_true_command_and_restores_frame_keys(tmp_path):
    pytest.importorskip("pyarrow")
    from drivesplit.profiling.reporting.integration import export_m4

    manifest = pd.read_csv(INDEX / "m6_junction_20.csv", dtype={"frame_id": str}).iloc[:2]
    manifest.to_csv(tmp_path / "index.csv", index=False)
    rows = []
    for row in manifest.itertuples():
        item = dict(frame_id=row.sample_id, method="apt", seed=42, rho_target=.5, skip_reason=None,
                    command=row.command, commentary_mode="regen", run_command=row.command,
                    q_p=json.dumps([[0, 0]] * 20), q_w=json.dumps([[0, 0]] * 10), n_tokens_llm=256)
        rows.extend([item, dict(item, run_command=6), dict(item, commentary_mode="held")])
    frames = tmp_path / "frames.parquet"
    pd.DataFrame(rows).to_parquet(frames)
    output = tmp_path / "export.jsonl"
    export_m4(frames, tmp_path / "index.csv", "test", output)
    assert load(output).sample_id.tolist() == manifest.sample_id.tolist()
    assert load(output).active_visual_tokens.tolist() == [256, 256]
