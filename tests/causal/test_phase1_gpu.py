"""Workstation smoke test: Phase-1 interventions with the real SimLingo on 2 real frames (opt-in).

    M5_RUN_GPU=1 SIMLINGO_CKPT_FILE=... M5_SAMPLE_CSV=... M5_DATA_ROOT=... \
        pytest -q -s tests/causal/test_phase1_gpu.py
"""

from __future__ import annotations

import math

import pytest

pytestmark = pytest.mark.gpu

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def setup():
    from drivesplit.causal import labels as L
    from drivesplit.causal import text as T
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
    recs = list(Phase0FrameSource(p0["sample_csv"], p0["data_root"], limit=2))
    return adapter, recs, L.load_lexicon(), T.load_template_bank()


def test_phase1_frames_on_real_model(setup) -> None:
    from drivesplit.causal import phase1 as P
    from drivesplit.causal.determinism import deterministic_mode

    adapter, recs, lex, bank = setup
    with deterministic_mode(42):
        fps = [P.run_phase1_frame(adapter, r, ops=P.PHASE1_OPS, seed=42, lexicon=lex, bank=bank) for r in recs]
    for fp in fps:
        print(f"\n{fp.frame_id} label={fp.decision_label} gen_ms={fp.ms_generate:.0f} | {fp.gen.text!r}")
        for o in fp.outcomes:
            d = o.drift or {}
            print(f"  {o.intervention:<10} {o.commentary_mode:<5} ade_p={d.get('ade_p', math.nan):.4f} "
                  f"ade_w={d.get('ade_w', math.nan):.4f} ms={o.ms:.0f} skipped={o.skipped} | {o.text!r}")
        # the model's own commentary must carry a decision the text ops can edit
        assert fp.decision_label != "unknown", fp.gen.text
        assert all(o.skipped is None for o in fp.outcomes)
        by = {(o.intervention, o.commentary_mode): o for o in fp.outcomes}
        assert by[("SELF", "held")].drift["ade_p"] < 1e-3
        assert by[("PARAPHRASE", "held")].text != fp.gen.text
        assert by[("CAM_BLANK", "regen")].drift["ade_p"] > 0
