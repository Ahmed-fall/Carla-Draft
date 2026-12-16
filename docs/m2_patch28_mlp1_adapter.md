# M2 Patch-28 Learned Adapter (feature-space distillation)

## Status / scope
- This is a **feature-space distillation** path (teacher-student feature matching), **not** proof of driving performance.
- No waypoint ADE/FDE / CARLA / SimLingo runtime integration claim from this change.
- New path is **opt-in** and disabled by default.

## Old vs new adapter
- **Old (kept, backward-compatible):** `SparseProjectionAdapter`
  - `drivesplit/vision/sparse_projection_adapter.py`
  - Linear `[B,N,1024] -> [B,N,896]`
  - Experimental baseline, not trained, not equivalent to original mlp1.
- **New:** `Patch28ToMLP1Adapter`
  - `drivesplit/vision/sparse_projection_adapter.py`
  - Linear `[B,N,1024] -> [B,N,4096]` (pre-MLP1 feature space)
  - 4,198,400 params (1024*4096 + 4096 bias)
  - Trainable; intended to feed frozen pretrained InternVL/SimLingo `mlp1`.

## Target tensor flow (fixed first-pass)
`Patch-28 hidden states [B,256,1024]`
-> `Patch28ToMLP1Adapter [B,256,4096]`
-> `frozen pretrained mlp1 [B,256,896]`
-> projected features `[B,256,896]`

Constraints (enforced when enabled):
- fixed full Patch-28 grid only (16x16, 256 tokens), `rho==1.0`
- `use_pretrained_sparse_encoder=True`
- pretrained `mlp1` required (no random replacement)
- no `pack_variable_length` in this first pass
- old 1024->896 adapter and new 1024->4096+mlp1 path cannot be enabled together

## Config (disabled by default)
`config.yaml` / runtime cfg under `patchifier`:
- `use_patch28_mlp1_adapter: false` (default behavior unchanged)
- `patch28_mlp1_adapter_in_dim: 1024` (default)
- `patch28_mlp1_adapter_out_dim: 4096` (default)

Existing keys remain unchanged (`use_sparse_projection_adapter` still controls old path).

## Output contract
`VisionOutput.tokens` remains `[B,N,1024]` (unchanged).
When enabled, aux fields are exposed:
- `aux_timing["patch28_pre_mlp1_tokens"]`: `[B,256,4096]`
- `aux_timing["projected_tokens"]`: `[B,256,896]` (post frozen mlp1)
- `aux_timing["projection_mode"] = "patch28_learned_adapter_plus_frozen_mlp1"`

## Training (Kaggle / local GPU)
Script: `scripts/train_m2_patch28_adapter_kaggle.py`

Data (provide one):
- preprocessed tensor dir (`.pt`/`.pth`, shape `[3,448,448]` or `[1,3,448,448]`)
- tensor manifest
- image dir (resized to 448 and ImageNet-normalized; simple deterministic preprocessing)
- `--synthetic_smoke` (pipeline smoke only, NOT real training)

Example:
```bash
python -B scripts/train_m2_patch28_adapter_kaggle.py \
  --model_id OpenGVLab/InternVL2-1B \
  --tensor_dir /kaggle/input/<preprocessed-tiles> \
  --output_dir /kaggle/working/m2_patch28_adapter \
  --epochs 1 --batch_size 8 --lr 1e-4 --dtype bf16 --seed 42
```

Resume:
```bash
python -B scripts/train_m2_patch28_adapter_kaggle.py ... --resume_from /kaggle/working/m2_patch28_adapter/patch28_mlp1_adapter.pt
```

Checkpoint: `patch28_mlp1_adapter.pt` (atomic save; refuses overwrite unless `--overwrite_checkpoint` or explicit resume). Contains adapter state, optimizer, config, epoch/step, history.

## Validation / baselines
Script: `scripts/validate_m2_patch28_adapter_kaggle.py`
Compares dense teacher, repeat×4 baseline (baseline only), and learned adapter (if checkpoint given).

```bash
python -B scripts/validate_m2_patch28_adapter_kaggle.py \
  --model_id OpenGVLab/InternVL2-1B \
  --tensor_dir /kaggle/input/<preprocessed-tiles> \
  --checkpoint /kaggle/working/m2_patch28_adapter/patch28_mlp1_adapter.pt \
  --output_json /kaggle/working/m2_patch28_adapter_val.json
```

## Limitations
- Fixed Patch-28 / rho=1.0 / 16x16 / 256 tokens only for new path.
- No mixed-scale support.
- No packing support for this new path.
- No SimLingo/CARLA runtime integration.
- No waypoint ADE/FDE evidence.
- Real training/validation not run in this local environment unless explicitly executed with real model/data.
