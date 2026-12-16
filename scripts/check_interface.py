#!/usr/bin/env python3
"""Integration Rule 1 gate: shared vision contract v2 plus budget guards (docs/DECISIONS.md D2, D3).

1. Registered vision modules (`drivesplit.registry`):
     forward(images, ego_state, nav: NavInput, rho) -> (tokens, area_k, aux_timing)
   For rho in {1, 0.7, 0.5, 0.35} with `policy.decision_mode=exact`:
     - the output passes `validate_vision_output`;
     - |effective_rho - rho| stays inside the budget lattice (1.5 tokens; 0.5 for exact-count methods);
     - the per-sample token count equals effective_rho * base and is below the base when rho < 1;
     - rho = 1 keeps every token (no compression).
2. SimLingo audit adapters on the tiny CPU SimLingo (skipped when third_party/simlingo is absent):
     - <IMG_CONTEXT> slots in the prompt == spliced tokens == the expected budget, and the realised rho
       is inside the lattice;
     - rho = 1 gives vanilla SimLingo's action bit for bit.

Exit code 0 = every check passed (skipped sections are reported); 1 = a check failed.
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Any, Dict, List, Sequence

RHOS = (1.0, 0.7, 0.5, 0.35)
EXACT_COUNT_METHODS = ("lofi", "tome")  # hit round(rho * base); the others move in 3-token merge steps
BASE = 128
EMBED = 64


class CheckFailed(Exception):
    pass


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise CheckFailed(msg)


def _sample_lengths(tokens: Any, aux: Dict[str, Any]) -> List[int]:
    if tokens.ndim == 3:
        return [int(tokens.shape[1])] * int(tokens.shape[0])
    cu = aux.get("cu_seqlens")
    _require(cu is not None, "packed [sum_N, D] tokens need aux['cu_seqlens']")
    cu = [int(c) for c in cu]
    return [b - a for a, b in zip(cu[:-1], cu[1:])]


def check_modules() -> None:
    import torch

    from drivesplit.config import load_config
    from drivesplit.interfaces import NavInput, validate_vision_output
    from drivesplit.registry import build_vision_module, list_vision_modules

    methods = list_vision_modules()
    print(f"[modules] contract v2 + budget guards across {methods}")
    torch.manual_seed(0)
    images = torch.randn(2, 2, 3, 224, 224)
    ego_state = torch.tensor([[12.0, 0.0, 0.0, 0.0], [4.5, 0.0, 0.0, 0.0]])
    nav = NavInput.build(torch.tensor([[[15.0, 0.0], [30.0, 2.0]], [[10.0, -1.0], [25.0, -3.0]]]),
                         torch.tensor([1, 4]), route_as="command")

    for method in methods:
        cfg = load_config(overrides=[f"vision.method={method}", f"vision.embed_dim={EMBED}",
                                     f"vision.base_num_tokens={BASE}", "policy.decision_mode=exact"])
        torch.manual_seed(0)
        module = build_vision_module(cfg)
        tol = (0.5 if method in EXACT_COUNT_METHODS else 1.5) / BASE + 1e-6
        rhos = (1.0,) if method == "vanilla" else RHOS
        report = []
        for rho in rhos:
            out = module(images, ego_state, nav, rho=rho)
            validate_vision_output(out, expected_embed_dim=EMBED, base_num_tokens=BASE)
            tokens, _, aux = out
            lengths = _sample_lengths(tokens, aux)
            eff = float(aux["effective_rho"])
            mean_len = sum(lengths) / len(lengths)
            _require(abs(mean_len / BASE - eff) <= 1e-6,
                     f"{method} rho={rho}: effective_rho {eff:.4f} != mean tokens / base {mean_len / BASE:.4f}")
            if rho == 1.0:
                _require(all(n == BASE for n in lengths) and eff == 1.0,
                         f"{method} rho=1: expected all {BASE} tokens, got {lengths} (effective_rho {eff})")
            else:
                _require(abs(eff - rho) <= tol,
                         f"{method} rho={rho}: |effective_rho {eff:.4f} - rho| > {tol:.4f} (budget not followed)")
                _require(all(n < BASE for n in lengths),
                         f"{method} rho={rho}: token counts {lengths} are not compressed below {BASE}")
            report.append(f"{rho:.2f}->{eff:.3f}")
        print(f"  [PASS] {method:10s} | rho -> effective: {', '.join(report)}")


def _simlingo_ready() -> bool:
    if any(importlib.util.find_spec(m) is None for m in ("hydra", "pytorch_lightning")):
        return False
    try:
        from drivesplit.causal.adapters.simlingo_paths import ensure_simlingo_importable

        ensure_simlingo_importable()
    except (FileNotFoundError, ImportError):
        return False
    return True


def check_adapters(names: Sequence[str] = ("random_split", "apt", "lofi", "tome")) -> bool:
    """Returns False when skipped (SimLingo absent)."""
    if not _simlingo_ready():
        print("[adapters] SKIP: third_party/simlingo, hydra or pytorch_lightning not available")
        return False
    import torch

    from drivesplit.calibration.adapters import build_m4_adapter
    from drivesplit.calibration.reduction import n_kept_exact
    from drivesplit.causal.adapters.random_split import IMG_CONTEXT, RandomSplitAdapter, merge_count
    from drivesplit.causal.adapters.simlingo_adapter import SimLingoAdapter
    from tests.causal import simlingo_fakes as F

    cfg = {"calibration": {"baselines": {"apt_entropy_bins": 16, "lofi_svd_rank": 16}}}
    model, tok = F.build_tiny_simlingo(seed=0)
    base = SimLingoAdapter(model, tok, F.get_conv_template, device="cpu", dtype=torch.float32,
                           num_image_tokens=F.NUM_IMAGE_TOKENS, max_new_tokens=8)
    full = int(base.num_image_tokens)
    n_blocks = F.N_TILES  # one 2x2 block per tile in the tiny model
    img_id = tok.convert_tokens_to_ids(IMG_CONTEXT)
    tiles = torch.randn(F.N_TILES, 3, F.TILE_HW, F.TILE_HW, generator=torch.Generator().manual_seed(0))

    def prep(ad):
        return ad.prepare_tiles("f", tiles, speed=5.0, target_point=(10.0, 0.5), target_point_next=(20.0, -1.0))

    vanilla = base.generate(prep(base))
    print(f"[adapters] slot / budget / rho=1 guards on the tiny SimLingo ({full} image tokens)")
    for name in names:
        exact = name in EXACT_COUNT_METHODS
        tol = (0.5 if exact else 1.5) / full + 1e-6
        report = []
        for rho in RHOS:
            ad = (RandomSplitAdapter.from_adapter(base, rho=rho, seed=42) if name == "random_split"
                  else build_m4_adapter(name, base, rho, cfg))
            expected = n_kept_exact(full, rho) if exact else full - 3 * merge_count(full, n_blocks, rho)
            p = prep(ad)
            slots = int((p.prompt_ids == img_id).sum())
            _require(slots == int(ad.num_image_tokens) == expected,
                     f"{name} rho={rho}: prompt slots {slots}, adapter tokens {ad.num_image_tokens}, expected {expected}")
            r = ad.generate(p)
            _require(int(r.n_tokens_llm) == expected, f"{name} rho={rho}: spliced {r.n_tokens_llm} tokens, expected {expected}")
            realised = expected / full
            _require(abs(realised - rho) <= tol, f"{name} rho={rho}: realised rho {realised:.3f} outside the lattice")
            if rho == 1.0:
                same = (torch.equal(torch.as_tensor(r.action.q_p), torch.as_tensor(vanilla.action.q_p))
                        and torch.equal(torch.as_tensor(r.action.q_w), torch.as_tensor(vanilla.action.q_w)))
                _require(same, f"{name} rho=1: action differs from vanilla SimLingo")
            report.append(f"{rho:.2f}->{expected}")
        print(f"  [PASS] {name:12s} | rho -> LLM image tokens: {', '.join(report)}")
    return True


def main() -> int:
    if importlib.util.find_spec("torch") is None:
        print("SKIP: PyTorch is not installed in this Python environment yet.")
        print("Install ML dependencies with `bash scripts/setup_env.sh` to run the full tensor check.")
        return 0
    try:
        check_modules()
        ran = check_adapters()
    except CheckFailed as exc:
        print(f"FAIL: {exc}")
        return 1
    print("ALL CHECKS PASSED (vision contract v2, budget guards"
          + (", adapter slot guards)" if ran else "; adapter section skipped)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
