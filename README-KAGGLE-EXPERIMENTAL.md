# DriveSPLIT-Experimental-Kaggle

This package validates five real frames on a Tesla T4. It does not contain
weights, credentials, raw archives, the 10K prediction archive, or the private
team repository.

## Exact Kaggle execution

1. Upload and extract `DriveSPLIT-Experimental-Kaggle.zip`.
2. Open `notebooks/experimental/DriveSPLIT-M2-Adaptive-Kaggle.ipynb`.
3. Set `ROOT` to the extracted directory if Kaggle used a different path.
4. Run every cell from top to bottom.

The notebook installs `requirements-kaggle.txt`, clones SimLingo, checks out
source revision `743b243afd6cf5ff51b9fa1f8cac86f22d569684`, downloads the public
checkpoint asset at revision `26c7c89e797d4e25bbf640013317af8da26a5454`, applies
the tracked external hook, and verifies the five-frame M6 manifest selection.

The intended runtime settings are batch size 1, FP16, eager/SDPA attention,
FlashAttention disabled, and no training or 10K benchmark launch.

## Gates

The dense validator must pass patch embeddings, positional/class-token
handling, ViT hidden states, pixel shuffle, MLP1, 896-dimensional outputs, and
official `extract_feature()` equivalence before adaptive execution is trusted.
Adaptive mode rejects Patch56 and placeholder mismatches. The mixed 14/28
projection adapter is structural and untrained; this package makes no trained
DriveSPLIT claim.

## Known GPU-only limitation

The Windows checkout cannot prove real InternVL/SimLingo generation,
teacher-forced driving outputs, T4 memory, or latency. Those results are
produced only by executing the notebook on Kaggle. A failed gate stops with the
source revision, checkpoint path, token counts, and requested corrective step.

