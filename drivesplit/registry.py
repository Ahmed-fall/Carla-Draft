"""Model registry allowing 1-flag vision swapping via `config.yaml` (`vision.method`)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from drivesplit.interfaces import BaseVisionModule

VisionBuilder = Callable[[Dict[str, Any]], BaseVisionModule]

_VISION_REGISTRY: Dict[str, VisionBuilder] = {}
_BUILTINS_LOADED: bool = False


def register_vision_module(name: str) -> Callable[[VisionBuilder], VisionBuilder]:
    """Decorator registering a vision module builder under a lowercase name."""
    key = name.strip().lower()

    def _decorator(builder: VisionBuilder) -> VisionBuilder:
        _VISION_REGISTRY[key] = builder
        return builder

    return _decorator


def _ensure_builtins_loaded() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    # Import built-in modules so their @register_vision_module decorators execute.
    import drivesplit.vision.vanilla  # noqa: F401
    import drivesplit.vision.multiscale_patchifier  # noqa: F401
    import drivesplit.policy.drivesplit_model  # noqa: F401
    import drivesplit.calibration.baselines  # noqa: F401

    _BUILTINS_LOADED = True


def list_vision_modules() -> List[str]:
    """Return sorted names of all registered vision methods."""
    _ensure_builtins_loaded()
    return sorted(_VISION_REGISTRY.keys())


def build_vision_module(cfg: Dict[str, Any]) -> BaseVisionModule:
    """Instantiate the vision module selected by `cfg['vision']['method']`."""
    _ensure_builtins_loaded()
    method = str(cfg.get("vision", {}).get("method", "vanilla")).strip().lower()
    if method not in _VISION_REGISTRY:
        available = ", ".join(sorted(_VISION_REGISTRY.keys()))
        raise KeyError(
            f"Unknown vision.method '{method}'. Registered methods: [{available}]"
        )
    return _VISION_REGISTRY[method](cfg)
