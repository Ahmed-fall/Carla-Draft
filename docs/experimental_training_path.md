# Experimental training path

Training is intentionally not launched by the Kaggle notebook. The first
real-data run should use the existing M2 warm-start objective and M3 trainer
only after the dense-14 and restricted adaptive gates pass on five real
frames.

Use `configs/experimental/m2_m3_adaptive.yaml` as the starting configuration:

- seeds 42, 43, and 44;
- frozen InternViT and language model;
- batch size 1 for the first adaptive run;
- rho grid `1.0, 0.85, 0.70, 0.50, 0.35`;
- M6's canonical 10,000-frame manifest;
- no automatic 10K benchmark or CARLA rollout.

The current repository contains synthetic M2 warm-start coverage and M3's
PPO/Lagrangian trainer. It does not contain a trained M2 splitter checkpoint,
and the real-data warm-start/trainer path has not been validated against the
external SimLingo checkpoint. Therefore no training result is reported here.
The first training job must log a unique run ID through the existing 64-column
experiment logger and retain the frozen-model setting in its provenance.

