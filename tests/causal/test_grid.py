"""Phase-1 grid (handoff Phase 1 item 5): models x rho x condition x mask_mode x seed."""

from __future__ import annotations

import pytest

from drivesplit.causal import grid as G


def test_cells_vanilla_once_per_seed():
    cells = G.grid_cells(["vanilla", "random_split"], [0.7, 0.5], [42, 43])
    assert [c.cell_id for c in cells] == [
        "vanilla_rho1_s42", "vanilla_rho1_s43",
        "random_split_rho0.7_s42", "random_split_rho0.7_s43",
        "random_split_rho0.5_s42", "random_split_rho0.5_s43",
    ]
    assert cells[0].rho == 1.0


def test_unknown_model_and_bad_rho():
    with pytest.raises(ValueError, match="model"):
        G.grid_cells(["split"], [0.5], [42])
    with pytest.raises(ValueError, match="rho"):
        G.grid_cells(["random_split"], [0.2], [42])


def test_mask_modes_per_model():
    van, rs = G.grid_cells(["vanilla", "random_split"], [0.5], [42])
    assert G.cell_mask_modes(van, ["mask_held", "mask_free"]) == ["none"]
    assert G.cell_mask_modes(rs, ["mask_held", "mask_free"]) == ["mask_held", "mask_free"]
    with pytest.raises(ValueError, match="mask_mode"):
        G.cell_mask_modes(rs, ["none"])


def test_conditions_and_ops():
    assert G.check_conditions(["clean", "FOG_0.7"]) == ["clean", "FOG_0.7"]
    with pytest.raises(ValueError, match="condition"):
        G.check_conditions(["RAIN"])
    # corruptions are the condition axis, not ops
    assert "NOISE_30" not in G.grid_ops(None, "same_shard_other_route")
    assert G.grid_ops(None, None) == ["SELF", "PARAPHRASE", "NEGATE", "DELETE", "CAM_BLANK", "CMD_SWAP"]
    with pytest.raises(ValueError, match="condition"):
        G.grid_ops("SELF,DARK", None)


def _summary(flag_sr=False):
    ci = {"low": 0.5, "high": 2.0}
    return {
        "n_frames": 10,
        "headline": {
            "denominator": "CAM_BLANK_regen",
            "rho_NEGATE__ade_p": {"value": 0.25, "log2": -2.0, "n": 10, "flagged": False, "ci": ci},
            "sr__ade_p": {"value": 2.0, "log2": 1.0, "n": 9, "flagged": flag_sr},
            "ms__ade_w": {"value": 0.3, "log2": None, "n": 10, "flagged": False},
        },
        "follow_through": {"NEGATE/held": {"rate": 0.4, "n": 5}},
    }


def test_long_rows():
    cell = G.grid_cells(["random_split"], [0.5], [43])[0]
    rows = G.long_rows(_summary(), grid_id="g", cell=cell, condition="FOG_0.7", mask_mode="mask_held",
                       rho_llm_realized=0.498)
    by = {(r["metric"], r["dist"]): r for r in rows}
    r = by[("rho_NEGATE", "ade_p")]
    assert (r["model"], r["rho_target"], r["seed"], r["condition"], r["mask_mode"]) == (
        "random_split", 0.5, 43, "FOG_0.7", "mask_held")
    assert (r["value"], r["log2"], r["ci_low"], r["ci_high"], r["rho_llm_realized"]) == (0.25, -2.0, 0.5, 2.0, 0.498)
    assert by[("sr", "ade_p")]["log2"] == 1.0 and by[("ms", "ade_w")]["value"] == 0.3
    ft = by[("follow_through", "NEGATE/held")]
    assert ft["value"] == 0.4 and ft["n"] == 5


def test_long_rows_blank_flagged_values():
    cell = G.grid_cells(["vanilla"], [], [42])[0]
    rows = G.long_rows(_summary(flag_sr=True), grid_id="g", cell=cell, condition="clean", mask_mode="none",
                       rho_llm_realized=1.0)
    sr = next(r for r in rows if r["metric"] == "sr")
    assert sr["flagged"] is True and sr["value"] is None and sr["log2"] is None
    assert sr["value_raw"] == 2.0


def test_long_rows_negate_by_label():
    """metrics.md C.8 (decided): rho_NEGATE is also reported per source label (headline denominator)."""
    s = _summary()
    s["by_label"] = {"stop": {"n_frames": 4, "rho_NEGATE__ade_p__den_CAM_BLANK_regen":
                              {"value": 0.1, "log2": None, "n": 4, "flagged": False},
                              "rho_NEGATE__ade_p__den_CAM_BLANK_held": {"value": 9.0, "n": 4, "flagged": False}},
                     "accel": {"n_frames": 3, "rho_NEGATE__ade_p__den_CAM_BLANK_regen":
                               {"value": 5.0, "n": 3, "flagged": True}}}
    cell = G.grid_cells(["vanilla"], [], [42])[0]
    rows = [r for r in G.long_rows(s, grid_id="g", cell=cell, condition="clean", mask_mode="none",
                                   rho_llm_realized=1.0) if r["metric"] == "rho_NEGATE_by_label"]
    by = {r["dist"]: r for r in rows}
    assert set(by) == {"ade_p:stop", "ade_p:accel"}
    assert by["ade_p:stop"]["value"] == 0.1 and by["ade_p:stop"]["n"] == 4
    assert by["ade_p:accel"]["value"] is None and by["ade_p:accel"]["flagged"] is True
