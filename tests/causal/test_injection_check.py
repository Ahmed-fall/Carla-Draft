"""Workstation integration test: real SimLingo checkpoint on 5 real frames (opt-in).

Run on the GPU machine:
    M5_RUN_GPU=1 SIMLINGO_CKPT_FILE=... M5_SAMPLE_CSV=... M5_DATA_ROOT=... \
        pytest -q tests/causal/test_injection_check.py
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.gpu

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def setup():
    from drivesplit.causal.adapters.simlingo_adapter import load_simlingo
    from drivesplit.causal.data import Phase0FrameSource
    from drivesplit.causal.determinism import resolve_dtype
    from drivesplit.config import load_config

    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    p0 = load_config()["causal"]["phase0"]
    adapter = load_simlingo(
        p0["checkpoint"], device="cuda", dtype=resolve_dtype(p0["dtype"]),
        hydra_config=p0.get("hydra_config"), pretrained_dir=p0.get("pretrained_dir"),
    )
    return adapter, list(Phase0FrameSource(p0["sample_csv"], p0["data_root"], limit=5))


def test_real_prompt_and_tokens(setup) -> None:
    adapter, recs = setup
    prep = adapter.prepare(recs[0])
    tok = adapter.tokenizer
    ids = prep.prompt_ids[0].tolist()
    assert ids.count(tok.convert_tokens_to_ids("<IMG_CONTEXT>")) == 512
    assert ids.count(tok.convert_tokens_to_ids("<TARGET_POINT>")) == 2
    assert tok.convert_ids_to_tokens(adapter._eos_id()) == "<|im_end|>"
    # image tokens come before the speed text (speed edits do not move vision positions)
    assert prep.query.index("</img>") < prep.query.index("Current speed:")


def test_generate_matches_drivingmodel_forward_on_real_frames(setup) -> None:
    from drivesplit.causal.adapters.simlingo_adapter import deterministic_heads
    from drivesplit.causal.determinism import deterministic_mode

    adapter, recs = setup
    for rec in recs[:2]:
        prep = adapter.prepare(rec)
        with deterministic_mode(42):
            ours = adapter.generate(prep)
            with torch.no_grad(), deterministic_heads(adapter.model.adaptors.driving):
                speed_wps, route, language = adapter.model(adapter._driving_input(prep))
        assert torch.equal(torch.from_numpy(ours.action.q_p).float(), route[0].float().cpu())
        assert torch.equal(torch.from_numpy(ours.action.q_w).float(), speed_wps[0].float().cpu())
        assert ours.text == language[0]


def test_self_injection_on_five_frames(setup) -> None:
    from drivesplit.causal.determinism import deterministic_mode
    from drivesplit.causal.injection import run_injection_frame

    adapter, recs = setup
    with deterministic_mode(42):
        results = [run_injection_frame(adapter, adapter.prepare(r)) for r in recs]
    for fi in results:
        print(fi.frame_id, fi.gen.text, fi.res_str.max_abs_m, fi.roundtrip_ids_equal)
        assert fi.res_id.passed and fi.res_id.max_abs_m == 0.0
        assert fi.gen.action.q_p.shape == (20, 2)
