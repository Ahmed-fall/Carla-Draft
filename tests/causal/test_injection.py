"""Tests for drivesplit.causal.injection (SELF re-injection, handoff 5.1/5.2) on the tiny SimLingo."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("hydra")
pytest.importorskip("pytorch_lightning")

from drivesplit.causal.adapters.simlingo_adapter import SimLingoAdapter  # noqa: E402
from drivesplit.causal.injection import injection_rows, run_injection_frame  # noqa: E402
from drivesplit.causal.io import FRAME_FIELDS  # noqa: E402

from . import simlingo_fakes as F  # noqa: E402


@pytest.fixture(scope="module")
def adapter():
    model, tok = F.build_tiny_simlingo(seed=0)
    return SimLingoAdapter(
        model, tok, F.get_conv_template, device="cpu", dtype=torch.float32,
        num_image_tokens=F.NUM_IMAGE_TOKENS, max_new_tokens=15,
    )


def _prep(adapter, seed=0):
    g = torch.Generator().manual_seed(seed)
    tiles = torch.randn(F.N_TILES, 3, F.TILE_HW, F.TILE_HW, generator=g)
    return adapter.prepare_tiles(f"S/R/{seed:04d}", tiles, speed=3.0, target_point=(10.0, 0.0), target_point_next=(20.0, 1.0))


def test_id_level_always_exact(adapter) -> None:
    fi = run_injection_frame(adapter, _prep(adapter))
    assert fi.res_id.passed and fi.res_id.max_abs_m == 0.0
    assert fi.tf_id.token_ids == fi.gen.token_ids


def test_string_level_consistent_with_roundtrip_flag(adapter) -> None:
    for seed in range(4):
        fi = run_injection_frame(adapter, _prep(adapter, seed))
        assert fi.roundtrip_ids_equal == (fi.tf_str.token_ids == fi.gen.token_ids)
        if fi.roundtrip_ids_equal:
            assert fi.res_str.max_abs_m == 0.0


def test_string_reinjection_keeps_eos_state(adapter) -> None:
    fi = run_injection_frame(adapter, _prep(adapter))
    assert fi.tf_str.eos_reached == fi.gen.eos_reached


def test_timing_recorded(adapter) -> None:
    fi = run_injection_frame(adapter, _prep(adapter))
    assert fi.ms_generate > 0.0 and fi.ms_teacher_force > 0.0


def test_injection_rows_have_spec_fields_and_levels(adapter) -> None:
    fi = run_injection_frame(adapter, _prep(adapter))
    rows = injection_rows(
        fi, run_id="r", git_commit="abc", seed=42, model="vanilla", scenario_name="S", decision_label="accel"
    )
    assert [r["reinjection"] for r in rows] == ["id", "string"]
    for r in rows:
        assert set(FRAME_FIELDS) <= set(r)
        assert r["intervention"] == "SELF" and r["commentary_mode"] == "held" and r["condition"] == "clean"
        assert r["mask_mode"] == "none" and r["rho_target"] is None
        assert r["n_tokens_vit"] == F.N_TILES * 1025 and r["n_tokens_llm"] == F.NUM_IMAGE_TOKENS
        assert r["frame_id"] == "S/R/0000"
        for k in ("passed", "passed_p", "passed_w", "max_abs_m", "eos_reached", "roundtrip_ids_equal", "commentary"):
            assert k in r
    assert rows[0]["passed"] is True and rows[0]["ade_p"] == 0.0
