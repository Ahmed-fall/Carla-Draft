#!/usr/bin/env python3
"""Integration Rule 1 Gate: Verify all registered vision modules obey the shared signature.

Checks:
    forward(images, ego_state, target_points, rho) -> (tokens, area_k, aux_timing)
across every registered method in `drivesplit.registry`.
"""

from __future__ import annotations

import sys

from drivesplit.config import load_config
from drivesplit.interfaces import validate_vision_output
from drivesplit.registry import build_vision_module, list_vision_modules


def main() -> None:
    try:
        import torch
    except ImportError:
        print("SKIP: PyTorch is not installed in this Python environment yet.")
        print("Install ML dependencies with `bash scripts/setup_env.sh` to run the full tensor check.")
        sys.exit(0)

    cfg = load_config()
    methods = list_vision_modules()
    print(f"Checking Integration Rule 1 across registered vision modules: {methods}")

    bsz = 2
    images = torch.randn(bsz, 2, 3, 224, 224)
    ego_state = torch.tensor([[12.0, 0.0, 0.0, 0.0], [4.5, 0.0, 0.0, 0.0]])
    target_points = torch.tensor([[[15.0, 0.0], [30.0, 2.0]], [[10.0, -1.0], [25.0, -3.0]]])

    for method in methods:
        m_cfg = load_config(overrides=[f"vision.method={method}", "vision.embed_dim=64", "vision.base_num_tokens=128"])
        module = build_vision_module(m_cfg)
        rho = 1.0 if method == "vanilla" else 0.50
        out = module(images, ego_state, target_points, rho=rho)
        validate_vision_output(out, expected_embed_dim=64, base_num_tokens=128)
        tokens, area_k, aux = out
        print(
            f"  [PASS] {method:10s} | tokens={tuple(tokens.shape)} | area_k={tuple(area_k.shape)} | "
            f"eff_rho={aux['effective_rho']:.3f} | t_total={aux.get('t_total_ms', 0.0):.2f} ms"
        )

    print("ALL REGISTERED VISION MODULES PASSED INTEGRATION RULE 1!")


if __name__ == "__main__":
    main()
