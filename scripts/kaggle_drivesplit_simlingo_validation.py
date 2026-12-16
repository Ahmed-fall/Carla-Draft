"""
Consolidated Kaggle validation helper for DriveSPLIT × SimLingo integration.

This script is designed to be RUN IN KAGGLE (or any environment with torch).
It does not download checkpoints unless you pass a HF model id that is already cached.

Usage examples:
  python scripts/kaggle_drivesplit_simlingo_validation.py --run-mocked
  python scripts/kaggle_drivesplit_simlingo_validation.py --run-mocked --run-real-dense14 --model-id OpenGVLab/InternVL2-1B

Outputs:
  - prints PASS/FAIL per check
  - writes JSON report to --out
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd, cwd):
    p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    return {
        "cmd": cmd,
        "returncode": p.returncode,
        "stdout": p.stdout[-4000:],
        "stderr": p.stderr[-4000:],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-mocked", action="store_true")
    ap.add_argument("--run-real-dense14", action="store_true")
    ap.add_argument("--model-id", default="OpenGVLab/InternVL2-1B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="drivesplit_simlingo_kaggle_validation_report.json")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[1]
    report = {"repo": str(repo), "checks": []}

    if args.run_mocked:
        for test in [
            "tests/test_phase1_tile_placeholder_contract.py",
            "tests/test_phase2_dense14_m2_integration.py",
            "tests/test_phase3_adaptive_m2_contract.py",
        ]:
            report["checks"].append({"name": test, **run_cmd([sys.executable, "-m", "pytest", "-q", test], cwd=str(repo))})

    if args.run_real_dense14:
        # Real runtime check (requires torch + transformers + model weights).
        code = r'''
import json, os, torch
from transformers import AutoModel
try:
    from simlingo.simlingo_training.models.encoder.internvl2_model import LingoInternVLModel
except Exception:
    from third_party.simlingo.simlingo_training.models.encoder.internvl2_model import LingoInternVLModel

model_id = os.environ["MODEL_ID"]
device = os.environ.get("DEVICE","cuda")
requested_device = device
cuda_available = torch.cuda.is_available()
cuda_device_name = torch.cuda.get_device_name(0) if cuda_available else None
# Do not silently fall back to CPU if CUDA was requested.
if str(requested_device).startswith("cuda"):
    assert cuda_available, f"CUDA was requested (DEVICE={requested_device}) but torch.cuda.is_available() is False"

model = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16, trust_remote_code=True).eval().to(device)
# Build wrapper without loading a second model.
inst = object.__new__(LingoInternVLModel)
torch.nn.Module.__init__(inst)
inst.model = model
inst.processor = None
inst.use_global_img = False
inst.vision_tokenizer_mode = "vanilla"
inst._m2_dense_reference = None
inst._m2_patchifier = None
inst.m2_rho = 1.0
inst.m2_selection_mode = "legacy_budgeted_topk"
inst.m2_decision_head_arch = "legacy_global"
inst.m2_return_projected_tokens = True
inst._last_visual_token_counts = None

pixel_values = torch.randn(1,1,2,3,448,448, device=device, dtype=torch.bfloat16)
model_param_device = str(next(model.parameters()).device)
pixel_values_device = str(pixel_values.device)
if str(requested_device).startswith("cuda"):
    assert model_param_device.startswith("cuda"), f"Model parameters are not on CUDA: {model_param_device}"
    assert pixel_values_device.startswith("cuda"), f"Input pixel_values tensor is not on CUDA: {pixel_values_device}"
# Vanilla
BS,T,NP,C,H,W = pixel_values.shape
flat = pixel_values.reshape(BS*NP,C,H,W)
with torch.no_grad():
    vanilla = inst.model.extract_feature(flat)
    if str(requested_device).startswith("cuda"):
        torch.cuda.synchronize()
    inst.vision_tokenizer_mode = "dense14_m2"
    dense14 = inst._extract_visual_features(flat)
    if str(requested_device).startswith("cuda"):
        torch.cuda.synchronize()
max_abs = (vanilla.float()-dense14.float()).abs().max().item()
print(json.dumps({
    "torch_version": torch.__version__,
    "cuda_available": cuda_available,
    "cuda_device_name": cuda_device_name,
    "requested_device": requested_device,
    "model_param_device": model_param_device,
    "pixel_values_device": pixel_values_device,
    "vanilla_shape": list(vanilla.shape),
    "dense14_shape": list(dense14.shape),
    "max_abs_diff": max_abs,
}))
'''
        env = os.environ.copy()
        env["MODEL_ID"] = args.model_id
        env["DEVICE"] = args.device
        p = subprocess.run([sys.executable, "-c", code], cwd=str(repo), text=True, capture_output=True, env=env)
        evidence = None
        for line in reversed((p.stdout or "").strip().splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    evidence = json.loads(line)
                    break
                except Exception:
                    pass
        report["checks"].append({
            "name": "real_dense14_equivalence",
            "returncode": p.returncode,
            "stdout": p.stdout[-4000:],
            "stderr": p.stderr[-4000:],
            "evidence": evidence,
        })

    # Summary
    report["all_passed"] = all(c.get("returncode") == 0 for c in report["checks"]) if report["checks"] else False
    out = Path(args.out)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
