# DriveSPLIT × SimLingo Vendored Migration Report

## Purpose
Make the DriveSPLIT × SimLingo integration self-contained inside the DriveSPLIT repository so Kaggle/clean-clone users do not need access to the original SimLingo repository.

## Source (preserved, unchanged)
- Original nested SimLingo repo: `third_party/simlingo/` (independent git repo, untouched)
- Original SimLingo remote: `https://github.com/RenzKa/simlingo.git`
- Original SimLingo base HEAD: `743b243afd6cf5ff51b9fa1f8cac86f22d569684` (branch `main`)
- Local SimLingo integration commit (preserved locally): `842ebdab93f25296e9c5a8fedccc1b659bb6531c` (`feature/drivesplit-adaptive-vision-integration`)

No push was made to the original SimLingo repository. No SimLingo git metadata was modified.

## Vendored destination
- Vendored copy: `simlingo/` (root of DriveSPLIT repo)
- Copied from: tracked files in local `third_party/simlingo` working tree (includes integration commit 842ebda).

## License / attribution findings
- SimLingo `LICENSE`: Apache License 2.0 (present; preserved in `simlingo/LICENSE`).
- SimLingo `LICENCE_Dataset`: separate SimLingo dataset non-commercial license (present; preserved in `simlingo/LICENCE_Dataset`).
- Redistribution of source code under Apache-2.0 is permitted with license/notice preservation. This migration preserves LICENSE and dataset license files and keeps attribution.
- No dataset contents were intentionally added; large dataset/archive/map binaries were excluded (see below).

## What was copied
- 6152 tracked source/doc/config files from SimLingo (git-tracked set), excluding large binary/data extensions.
- The 5 integration-modified files were verified identical to the nested SimLingo integration commit:
  - `simlingo/simlingo_training/dataloader/datamodule.py`
  - `simlingo/simlingo_training/models/encoder/internvl2_model.py`
  - `simlingo/simlingo_training/models/encoder/vlm.py`
  - `simlingo/simlingo_training/utils/internvl2_utils.py`
  - `simlingo/simlingo_training/team_code/agent_simlingo.py`

## Excluded (documented)
Excluded by extension (large/non-source/runtime artifacts): `.h5`, `.npy`, `.zip`, `.mp4`, `.ckpt`, `.pth`, `.pt`, `.bin`, `.safetensors`, `.avi`.
Total excluded: 86 files. Examples include CARLA map `.h5` files, speed-limit `.npy` files, `data/simlingo.zip`, and `Bench2Drive/assets/overview.mp4`.
Not copied: `third_party/simlingo/.git` (preserved in original nested repo only).

## Integration/path adjustments (minimal)
- `simlingo/simlingo_training/models/encoder/internvl2_model.py` (vendored copy only): made drivesplit import root-detection robust for both nested (`third_party/simlingo/...`) and vendored (`simlingo/...`) layouts. Original nested repo file was not modified.
- `tests/test_phase1_tile_placeholder_contract.py`, `tests/test_phase2_dense14_m2_integration.py`, `tests/test_phase3_adaptive_m2_contract.py`: prefer vendored `simlingo/` path, fallback to `third_party/simlingo/`.
- `scripts/kaggle_drivesplit_simlingo_validation.py`: try vendored `simlingo.simlingo_training...` import first, fallback to `third_party.simlingo...`.
- Added `simlingo/__init__.py` and `simlingo/simlingo_training/__init__.py` to support package import from vendored layout.

## Static validation
- 5 integration files hash-matched between nested SimLingo commit and vendored copy (before minimal vendored-only path-robustness edit in vendored internvl2_model.py; all other 4 matched exactly after copy).
- No `.git` directory copied into vendored `simlingo/`.
- Python syntax/compile checks to run before commit: modified tests/script and vendored python files as needed.
- No Torch/CUDA runtime validation executed here (pending Kaggle).

## Kaggle clean-clone setup (one repository)
```bash
git clone --branch feature/self-contained-drivesplit-simlingo --single-branch https://github.com/Ahmed-fall/Carla-Draft.git Carla-Draft
cd Carla-Draft

# Sanity checks
ls simlingo/simlingo_training/models/encoder/internvl2_model.py
ls drivesplit/vision/multiscale_patchifier.py

# Run mocked contract tests
python -m pytest -q tests/test_phase1_tile_placeholder_contract.py tests/test_phase2_dense14_m2_integration.py tests/test_phase3_adaptive_m2_contract.py

# Real model check (requires torch/transformers/model)
python scripts/kaggle_drivesplit_simlingo_validation.py --run-mocked --run-real-dense14 --model-id OpenGVLab/InternVL2-1B --device cuda --out /kaggle/working/drivesplit_simlingo_kaggle_validation_report.json
```

No clone of `RenzKa/simlingo` is required for the vendored integration source.
