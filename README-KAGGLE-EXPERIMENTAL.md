# DriveSPLIT-Experimental-Kaggle

This package validates five real frames on a Tesla T4. It does not contain
weights, credentials, raw archives, the 10K prediction archive, or the private
team repository.

## Exact Kaggle execution

1. Attach `amr120230247/drivesplit-experimental-kaggle-final` and the existing
   `amr120230247/drivesplit-m6-simlingo-10k-shards` dataset to a private GPU notebook.
2. Open `notebooks/experimental/DriveSPLIT-M2-Adaptive-Kaggle.ipynb` and enable a Tesla T4.
3. Run all cells. The notebook locates both mounts, validates their inventory,
   and executes the real five-frame model runner automatically.

The notebook installs `requirements-kaggle.txt`, clones SimLingo, checks out
source revision `743b243afd6cf5ff51b9fa1f8cac86f22d569684`, downloads the public
checkpoint asset at revision `26c7c89e797d4e25bbf640013317af8da26a5454`, applies
the tracked external hook, and verifies the five-frame M6 manifest selection.
The requirements overlay deliberately excludes Torch, Torchvision, NumPy,
OpenCV, Pillow, and CUDA packages so Kaggle's working binary stack is retained.

Build the upload directory and downloadable ZIP from committed source with
`python scripts/build_kaggle_experimental_package.py`. The builder rejects
stale binary pins, compiles notebook cells, and executes a clean-room package
preflight. Upload its printed staging directory; do not reuse an older `dist`
directory. Version 15 failed because its manually staged requirements file
still pinned a second Torch wheel, which could not import on Kaggle.

The intended runtime settings are batch size 1, FP16, eager attention,
FlashAttention disabled, and no training or 10K benchmark launch.

## Gates

The dense validator must pass patch embeddings, positional/class-token
handling, ViT hidden states, pixel shuffle, MLP1, 896-dimensional outputs, and
official `extract_feature()` equivalence before adaptive execution is trusted.
Adaptive mode rejects Patch56 and placeholder mismatches. The mixed 14/28
projection adapter is structural and untrained; this package makes no trained
DriveSPLIT claim.

## Completion and results

`prepared` is an intermediate stage. The notebook calls
`scripts/run_kaggle_real_adaptive.py` after the dense reference check. It writes
`drivesplit_real_adaptive_results.json`, `drivesplit_validation_status.json`,
and `DriveSPLIT-Five-Frame-GPU-Results.zip` to Kaggle output. A failed gate
retains completed records and a traceback. Only a result with all required
gates passed receives `validation_completed`.

Version 14 ran all 35 generation and teacher-force pairs. Its structural
adaptive path reduced the ViT input from 1024 patches per tile to 871, 718,
511 or 358, depending on budget. Its projected LLM output remained at 512
image tokens. That is expected for the 256-output-token-per-tile M2 projection
and is reported separately from pre-ViT compression; it is not a failure gate.
The structural 14/28 adapter has no trained checkpoint.

The compact five-frame manifest contains one copied junction-distance value
in `ego_speed` for sample `7bfb78474c7b4317f1f59d18`. The full 10K manifest
and original measurement record give 15.742525100708008 m/s. The runner uses
the original measurement record for inference and reports the discrepancy.

