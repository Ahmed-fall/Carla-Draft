import warnings

import numpy as np
import pandas as pd
import pytest

from drivesplit.calibration.junctions import sample_junction_frames

BINS = [0, 5, 10, 15, 20]
COLS = ["scenario", "route", "frame", "town", "speed", "target_speed", "tp_x", "tp_y",
        "tpn_x", "tpn_y", "command", "junction", "hazards", "brake", "aug_translation",
        "cause_class", "cause_visible", "decision_lon", "decision_lat", "template",
        "commentary", "rgb_path", "speed_bin"]


def _row(i, cmd, d):
    r = dict.fromkeys(COLS, 0)
    r.update(scenario="s", route="r", frame=i, town="Town01", tp_x=float(d), tp_y=0.0,
             command=cmd, rgb_path=f"f{i}.png")
    return r


def _write(tmp_path, spec, name="idx.csv"):
    """spec: list of (command, d, count)."""
    rows, i = [], 0
    for cmd, d, n in spec:
        for k in range(n):
            rows.append(_row(i, cmd, d + 0.01 * k))
            i += 1
    p = tmp_path / name
    pd.DataFrame(rows, columns=COLS).to_csv(p, index=False)
    return p


def _full(tmp_path, per_cell=50):
    spec = [(c, b + 0.5, per_cell) for c in (1, 2, 3) for b in (0, 5, 10, 15)]
    return _write(tmp_path, spec)


def test_sampler_counts_and_short_cells(tmp_path):
    spec = [(c, b + 0.5, 50) for c in (1, 2, 3) for b in (0, 5, 10, 15)]
    spec = [s for s in spec if not (s[0] == 1 and s[1] == 0.5)] + [(1, 0.5, 3)]
    p = _write(tmp_path, spec)
    frames, counts = sample_junction_frames(p, BINS, 120, 0)
    assert len(frames) == 120
    assert list(counts.columns) == ["command", "dist_bin", "available", "quota", "taken"]
    assert len(counts) == 12
    first = counts.iloc[0]
    assert (first["command"], first["dist_bin"]) == (1, "0-5")
    assert first["available"] == 3 and first["taken"] == 3
    assert counts["taken"].sum() == 120
    assert (counts["taken"] <= counts["available"]).all()
    assert set(frames.columns) == set(COLS) | {"d_junction_m", "dist_bin"}


def test_remainder_goes_to_first_cells(tmp_path):
    frames, counts = sample_junction_frames(_full(tmp_path), BINS, 14, 0)
    assert list(counts["quota"]) == [2, 2] + [1] * 10
    assert counts["taken"].sum() == 14


def test_waterfilling_redistribution(tmp_path):
    spec = [(c, b + 0.5, 50) for c in (1, 2, 3) for b in (0, 5, 10, 15)]
    spec = [s for s in spec if not (s[0] == 1 and s[1] in (0.5, 5.5))] + [(1, 0.5, 1), (1, 5.5, 2)]
    p = _write(tmp_path, spec)
    frames, counts = sample_junction_frames(p, BINS, 24, 1)
    assert len(frames) == 24
    assert list(counts["taken"][:2]) == [1, 2]
    assert counts["taken"].sum() == 24
    # quota 2 each; cell 0 is short by 1, so the single leftover goes to the first spare cell
    assert list(counts["taken"][2:]) == [3] + [2] * 9


def test_out_of_range_and_other_commands_dropped(tmp_path):
    spec = [(1, 2.0, 5), (1, 25.0, 5), (4, 2.0, 5), (2, 7.0, 5), (3, 12.0, 5)]
    frames, counts = sample_junction_frames(_write(tmp_path, spec), BINS, 100, 0)
    assert len(frames) == 15
    assert set(frames["command"]) == {1, 2, 3}
    assert frames["d_junction_m"].lt(20).all()


def test_fewer_than_total_warns(tmp_path):
    p = _write(tmp_path, [(1, 2.0, 5)])
    with pytest.warns(UserWarning):
        frames, _ = sample_junction_frames(p, BINS, 100, 0)
    assert len(frames) == 5


def test_sorted_output(tmp_path):
    frames, _ = sample_junction_frames(_full(tmp_path), BINS, 60, 0)
    keys = list(zip(frames["scenario"], frames["route"], frames["frame"]))
    assert keys == sorted(keys)


def test_sampler_missing_columns(tmp_path):
    p = _full(tmp_path)
    df = pd.read_csv(p).drop(columns=["tp_x"])
    df.to_csv(p, index=False)
    with pytest.raises(KeyError) as e:
        sample_junction_frames(p, BINS, 60, 0)
    assert "tp_y" in str(e.value) and "command" in str(e.value)


def test_sampler_is_seeded(tmp_path):
    p = _full(tmp_path)
    a, _ = sample_junction_frames(p, BINS, 60, 7)
    b, _ = sample_junction_frames(p, BINS, 60, 7)
    c, _ = sample_junction_frames(p, BINS, 60, 8)
    pd.testing.assert_frame_equal(a, b)
    assert list(a["frame"]) != list(c["frame"])


def test_multi_round_waterfill(tmp_path):
    # 12 cells, quota 3. Cells 0-3 empty (shortfall 12); cell 4 has only 4 frames.
    # Round 1: 12 over 8 spare cells -> 1 each, extra to cells 4-7; cell 4 caps at 4, 1 left over.
    # Round 2: that 1 goes to the first remaining spare cell (cell 5).
    spec = [(2, 0.5, 4)] + [(c, b + 0.5, 50) for c in (2, 3) for b in (0, 5, 10, 15)][1:]
    p = _write(tmp_path, spec)
    frames, counts = sample_junction_frames(p, BINS, 36, 0)
    assert list(counts["taken"]) == [0, 0, 0, 0, 4, 6, 5, 5, 4, 4, 4, 4]
    assert len(frames) == 36


def test_string_ids_survive_roundtrip(tmp_path):
    p = _full(tmp_path)
    df = pd.read_csv(p, dtype={"scenario": str, "route": str})
    df["route"] = "0012"
    df["scenario"] = "007"
    df.to_csv(p, index=False)
    frames, _ = sample_junction_frames(p, BINS, 12, 0)
    assert set(frames["route"]) == {"0012"}
    assert set(frames["scenario"]) == {"007"}
