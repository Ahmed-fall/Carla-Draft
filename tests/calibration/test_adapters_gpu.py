"""Workstation smoke test: APT / LoFi / ToMe adapters on the real SimLingo checkpoint (opt-in).

    M5_RUN_GPU=1 SIMLINGO_CKPT_FILE=... pytest -q -s tests/calibration/test_adapters_gpu.py

Synthetic input (normalised random tiles, seed 0): no dataset needed.
"""

from __future__ import annotations

import os
import time

import pytest

pytestmark = pytest.mark.gpu

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

NAMES = ["apt", "lofi", "tome"]
EXPECT_TOKENS = {"apt": 257, "lofi": 256, "tome": 256}  # rho 0.5 of 512 (a merge removes 3 per block)
RHO = 0.5


@pytest.fixture(scope="module")
def setup():
    from drivesplit.causal.adapters.simlingo_adapter import load_simlingo
    from drivesplit.causal.determinism import resolve_dtype
    from drivesplit.config import load_config

    ckpt = os.environ.get("SIMLINGO_CKPT_FILE")
    if not ckpt:
        pytest.skip("SIMLINGO_CKPT_FILE is not set (path to the SimLingo pytorch_model.pt)")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    cfg = load_config()
    p0 = cfg["causal"]["phase0"]
    base = load_simlingo(
        ckpt, device="cuda", dtype=resolve_dtype(p0["dtype"]),
        hydra_config=p0.get("hydra_config"), pretrained_dir=p0.get("pretrained_dir"),
        route_as="command",
    )
    return base, cfg


def _tiles(base):
    g = torch.Generator().manual_seed(0)
    return torch.randn(base.n_tiles, 3, 448, 448, generator=g)


@pytest.mark.parametrize("name", NAMES)
def test_adapter_on_real_model(setup, name) -> None:
    from drivesplit.calibration.adapters import build_m4_adapter

    base, cfg = setup
    ad = build_m4_adapter(name, base, RHO, cfg)
    assert ad.n_kept() == EXPECT_TOKENS[name] == ad.num_image_tokens
    prep = ad.prepare_tiles("smoke", _tiles(base), speed=5.0, target_point=(12.0, -3.0),
                            target_point_next=(12.0, -3.0), command=1, next_command=4)
    assert prep.query.count("<IMG_CONTEXT>") == ad.n_kept()
    with torch.no_grad():
        ad.generate(prep)  # warm-up
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen = ad.generate(prep)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        tf = ad.teacher_force(prep, token_ids=gen.token_ids)
    print(f"\n{name}: n_tokens_llm={gen.n_tokens_llm} realized_rho={ad.realized_rho:.4f} "
          f"generate={ms:.0f} ms text={gen.text!r}")
    assert np.isfinite(gen.action.q_p).all() and np.isfinite(gen.action.q_w).all()
    assert gen.n_tokens_llm == EXPECT_TOKENS[name]
    assert ad.last_reduction is not None
    ade_p = np.linalg.norm(np.asarray(tf.action.q_p) - np.asarray(gen.action.q_p), axis=-1).mean()
    ade_w = np.linalg.norm(np.asarray(tf.action.q_w) - np.asarray(gen.action.q_w), axis=-1).mean()
    print(f"{name}: injection ade_p={ade_p:.2e} ade_w={ade_w:.2e}")
    assert ade_p < 1e-3 and ade_w < 1e-3
