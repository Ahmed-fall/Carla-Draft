"""scripts/check_interface.py: the budget guards pass on the real modules and catch a module ignoring rho."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from drivesplit import registry  # noqa: E402
from drivesplit.interfaces import BaseVisionModule, VisionOutput  # noqa: E402
from scripts import check_interface as C  # noqa: E402


def test_registered_modules_pass_the_budget_guards():
    C.check_modules()


class _IgnoresRho(BaseVisionModule):
    """The Phase-0 bug: returns every token for any rho while reporting the requested budget."""

    method_name = "ignores_rho"

    def forward(self, images, ego_state, nav, rho=1.0):
        bsz = images.shape[0]
        tokens = torch.zeros(bsz, self.base_num_tokens, self.embed_dim)
        aux = {"t_patch_ms": 0.0, "t_vit_ms": 0.0, "num_tokens": self.base_num_tokens, "effective_rho": float(rho)}
        return VisionOutput(tokens, torch.ones(bsz, self.base_num_tokens, dtype=torch.long), aux)


def test_a_module_ignoring_rho_fails(monkeypatch):
    registry._ensure_builtins_loaded()
    monkeypatch.setitem(registry._VISION_REGISTRY, "ignores_rho", lambda cfg: _IgnoresRho(cfg))
    monkeypatch.setattr(registry, "list_vision_modules", lambda: ["ignores_rho"])
    with pytest.raises(C.CheckFailed, match="ignores_rho rho=0.7"):
        C.check_modules()
