"""Workstation pre-flight: check everything a long M5 run needs before starting it.

    python scripts/m5_preflight.py [--config config.yaml] [section.key=value ...]

Each check returns Result(name, status, detail) with status OK / WARN / FAIL. The exit code is 1
if any check fails. Nothing is downloaded or modified (except a probe file in results_dir).
"""

from __future__ import annotations

import csv
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

OK, WARN, FAIL = "OK", "WARN", "FAIL"
REPO_ROOT = Path(__file__).resolve().parents[2]
PathLike = Union[str, Path]


@dataclass(frozen=True)
class Result:
    name: str
    status: str
    detail: str


def exact_pins(requirements: PathLike) -> Dict[str, str]:
    pins = {}
    for line in Path(requirements).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        m = re.fullmatch(r"([A-Za-z0-9_.\-]+)==([^\s;,]+)", line)
        if m:
            pins[m.group(1)] = m.group(2)
    return pins


def check_packages(pins: Mapping[str, str]) -> List[Result]:
    out = []
    for name, want in pins.items():
        try:
            have = _version(name)
        except PackageNotFoundError:
            out.append(Result(f"package {name}", FAIL, f"missing (need {want})"))
            continue
        status = OK if have == want else FAIL
        out.append(Result(f"package {name}", status, have if status == OK else f"{have}, need {want}"))
    return out


def _cuda_info() -> Optional[Tuple[str, float]]:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    p = torch.cuda.get_device_properties(0)
    return p.name, p.total_memory / 2**30


def check_cuda(min_gb: float = 11.0, _info: Callable[[], Optional[Tuple[str, float]]] = _cuda_info) -> Result:
    info = _info()
    if info is None:
        return Result("CUDA GPU", FAIL, "no CUDA device (model runs need the 12 GB workstation)")
    name, gb = info
    if gb < min_gb:
        return Result("CUDA GPU", WARN, f"{name}, {gb:.1f} GB < {min_gb:g} GB: the runs may not fit")
    return Result("CUDA GPU", OK, f"{name}, {gb:.1f} GB")


def check_no_flash_attn(_find: Callable[[str], Any] = find_spec) -> Result:
    """docs/DECISIONS.md D8: with flash-attn installed InternVL leaves the eager attention path."""
    if _find("flash_attn") is not None:
        return Result("no flash-attn", FAIL, "flash_attn is installed; uninstall it (docs/DECISIONS.md D8)")
    return Result("no flash-attn", OK, "not installed")


def check_simlingo(root: PathLike, pinned: str) -> Result:
    root = Path(root)
    if not (root / ".git").exists():
        return Result("SimLingo clone", FAIL, f"{root} is not a git clone (see runbook step 1)")
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        return Result("SimLingo clone", FAIL, f"git rev-parse failed: {e}")
    if head != pinned:
        return Result("SimLingo clone", FAIL, f"HEAD {head[:12]} != pinned {pinned[:12]}")
    return Result("SimLingo clone", OK, f"{root} @ {head[:12]}")


def check_checkpoint(checkpoint: PathLike, hydra_config: Optional[PathLike]) -> List[Result]:
    ckpt = Path(checkpoint)
    if not ckpt.is_file():
        return [Result("checkpoint", FAIL, f"{ckpt} not found (SIMLINGO_CKPT_FILE)")]
    out = [Result("checkpoint", OK, f"{ckpt} ({ckpt.stat().st_size / 2**30:.2f} GB)")]
    cfg_path = Path(hydra_config) if hydra_config else ckpt.parent.parent.parent / ".hydra" / "config.yaml"
    if not cfg_path.is_file():
        out.append(Result("hydra config", FAIL, f"{cfg_path} not found (set causal.phase0.hydra_config)"))
        return out
    import yaml

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if (cfg.get("data_module") or {}).get("use_global_img"):
        out.append(Result("hydra config", FAIL, f"{cfg_path}: use_global_img is true; the audit assumes 2 tiles"))
    else:
        variant = ((cfg.get("model") or {}).get("vision_model") or {}).get("variant", "?")
        out.append(Result("hydra config", OK, f"{cfg_path} (variant {variant})"))
    return out


def check_pretrained(pretrained_dir: Optional[PathLike], pinned: str = "") -> Result:
    d = Path(pretrained_dir) if pretrained_dir else Path("pretrained") / "InternVL2-1B"
    if (d / "conversation.py").is_file():
        if not pinned:
            return Result("InternVL2-1B code", OK, str(d))
        # huggingface_hub writes the downloaded commit on the first line of this file
        meta = d / ".cache" / "huggingface" / "download" / "conversation.py.metadata"
        have = (meta.read_text(encoding="utf-8").splitlines() or [""])[0].strip() if meta.is_file() else ""
        if not have:
            return Result("InternVL2-1B code", WARN, f"{d}: revision unknown, need {pinned[:12]} (runbook step 2)")
        if have != pinned:
            return Result("InternVL2-1B code", FAIL, f"{d}: revision {have[:12]} != pinned {pinned[:12]}")
        return Result("InternVL2-1B code", OK, f"{d} @ {have[:12]}")
    return Result("InternVL2-1B code", WARN, f"{d} missing: load_simlingo will download it (needs internet)")


def check_frames(sample_csv: PathLike, data_root: PathLike) -> Result:
    from drivesplit.causal.data import member_paths_for

    sample_csv, data_root = Path(sample_csv), Path(data_root)
    if not sample_csv.is_file():
        return Result("phase-0 frames", FAIL, f"sample CSV {sample_csv} not found (M5_SAMPLE_CSV)")
    with sample_csv.open(encoding="utf-8", newline="") as fh:
        rgb_paths = [r["rgb_path"] for r in csv.DictReader(fh)]
    missing = 0
    first = None
    for rp in rgb_paths:
        for member in member_paths_for(rp).values():
            if not (data_root / member).is_file():
                missing += 1
                first = first or str(data_root / member)
    if missing:
        return Result("phase-0 frames", FAIL, f"{missing} of {3 * len(rgb_paths)} files missing under {data_root}, "
                                              f"e.g. {first} (run scripts/m5_extract_frames.py)")
    return Result("phase-0 frames", OK, f"{len(rgb_paths)} frames x 3 files under {data_root}")


def check_templates(templates_dir: Optional[PathLike] = None) -> Result:
    from drivesplit.causal.labels import default_templates_dir

    try:
        d = Path(templates_dir) if templates_dir else default_templates_dir()
    except FileNotFoundError as e:
        return Result("commentary templates", FAIL, str(e))
    need = [d / "commentary_augmented.json", d / "commentary_subsentence.json"]
    missing = [str(p) for p in need if not p.is_file()]
    return Result("commentary templates", FAIL if missing else OK, ", ".join(missing) or str(d))


def check_results_dir(results_dir: PathLike, min_free_gb: float = 5.0) -> Result:
    d = Path(results_dir)
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / ".m5_preflight_probe"
        probe.write_text("ok")
        probe.unlink()
    except OSError as e:
        return Result("results dir", FAIL, f"{d} not writable: {e}")
    free = shutil.disk_usage(d).free / 2**30
    if free < min_free_gb:
        return Result("results dir", WARN, f"{d}: only {free:.1f} GB free")
    return Result("results dir", OK, f"{d} ({free:.0f} GB free)")


def check_logger() -> Result:
    import os

    try:
        import fcntl  # noqa: F401
    except ImportError:
        if os.name == "nt":
            return Result("experiment_log writer", OK,
                          "no fcntl (Windows): the M5 CLIs use drivesplit/causal/winlock.py (msvcrt lock)")
        return Result("experiment_log writer", WARN, "fcntl missing: M6's log_experiment_run will fail")
    if getattr(fcntl, "__m5_winlock__", False):
        return Result("experiment_log writer", OK, "M5 Windows stand-in for fcntl (msvcrt lock)")
    return Result("experiment_log writer", OK, "fcntl available")


def run_all(cfg: Mapping[str, Any]) -> List[Result]:
    from drivesplit.causal.adapters.simlingo_paths import simlingo_root

    causal = cfg["causal"]
    p = {**causal.get("phase0", {}), **(causal.get("phase1") or {})}
    results: List[Result] = []
    req = REPO_ROOT / "requirements-m5.txt"
    if req.is_file():
        results += check_packages(exact_pins(req))
    results.append(check_cuda())
    results.append(check_no_flash_attn())
    try:
        results.append(check_simlingo(simlingo_root(), cfg.get("upstream_pins", {}).get("simlingo_commit", "")))
    except FileNotFoundError as e:  # no checkout yet: report it and run the other checks
        results.append(Result("SimLingo clone", FAIL, str(e)))
    results += check_checkpoint(p["checkpoint"], p.get("hydra_config"))
    results.append(check_pretrained(p.get("pretrained_dir"),
                                    cfg.get("upstream_pins", {}).get("internvl2_revision", "")))
    results.append(check_frames(p["sample_csv"], p["data_root"]))
    results.append(check_templates())
    results.append(check_results_dir(p["results_dir"]))
    results.append(check_logger())
    return results


def format_results(results: List[Result]) -> str:
    w = max(len(r.name) for r in results) if results else 0
    return "\n".join(f"[{r.status:<4}] {r.name:<{w}}  {r.detail}" for r in results)


def exit_code(results: List[Result]) -> int:
    return 1 if any(r.status == FAIL for r in results) else 0


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    from drivesplit.config import load_config

    ap = argparse.ArgumentParser(description="M5 workstation pre-flight check")
    ap.add_argument("--config", default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    results = run_all(load_config(args.config, overrides=args.overrides))
    print(format_results(results))
    code = exit_code(results)
    print("\nREADY" if code == 0 else "\nNOT READY: fix the FAIL lines above")
    return code
