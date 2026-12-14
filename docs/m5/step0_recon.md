# Step 0 recon: SimLingo facts F1–F9 (Member 5)

- SimLingo repo: https://github.com/RenzKa/simlingo, pinned commit **`743b243afd6cf5ff51b9fa1f8cac86f22d569684`** (2025-08-25, upstream HEAD on 2026-12-14), cloned to `third_party/simlingo` (gitignored).
- All paths below are relative to `third_party/simlingo/`. Line numbers refer to the pinned commit.
- Checkpoint (HF `RenzKa/simlingo`) and base weights (`OpenGVLab/InternVL2-1B`) were **not** available locally. Items marked *runtime* need to be confirmed on the workstation once they are downloaded.

## 1. Facts F1–F9

| # | Verdict | Evidence (file · function · line) |
|---|---|---|
| F1 | **Confirmed for the agent; corrected for offline frames** | `team_code/agent_simlingo.py` · `LingoAgent.tick`: L371-372 JPEG encode/decode, L374 BGR→RGB, L375 crop `rgb[:int(H - (H*4.8)//16)]`, L389 `build_transform(input_size=448)`, L394 `dynamic_preprocess(image_size=448, use_thumbnail=use_global_img, max_num=2)`. `use_global_img` defaults to `False` (`simlingo_training/config.py` L111), and the agent hardcodes `num_patches_all = 2` (L636), so there are 2 tiles and no thumbnail. Geometry: 1024×512 → crop to 1024×359 → aspect 2.85 → grid (2,1) → resize 896×448 (`utils/internvl2_utils.py` · `dynamic_preprocess` L231-267; this does not preserve the aspect ratio) → 2 tiles of 448², ImageNet mean/std (`build_transform` L206-214). **Correction:** the offline training loader (`dataloader/dataset_base.py` · `load_images` L457-467) uses `cv2.imread` → BGR→RGB → crop, with **no JPEG re-encode**, because the stored frames are already JPEG. The audit's `prepare()` on dataset frames must follow this path, not the agent's. *Runtime:* confirm `use_global_img: false` in the checkpoint's `.hydra/config.yaml`. |
| F2 | **Confirmed structurally; numbers at runtime** | `models/encoder/internvl2_model.py` · `replace_placeholder_tokens` L114 `self.model.extract_feature(pixel_values)` (InternVL2 remote code: ViT + pixel shuffle + `mlp1`), with features scattered into `<IMG_CONTEXT>` slots at L122-124. Tokens per tile = `(image_size // patch_size)**2 * downsample_ratio**2` (`agent_simlingo.py` L605) = (448/14)² × 0.5² = 256, so 2 tiles give **512** context tokens (L636-638). LLM = InternVL2-1B language model (Qwen2-0.5B) with LoRA r=32, α=64 on all linear layers (`simlingo_training/config/experiment/simlingo_seed1.yaml`). *Runtime:* `downsample_ratio == 0.5`, `patch_size == 14` from the HF config. |
| F3 | **Confirmed, with one note** | Prompt `f"Current speed: {speed} m/s. {prompt_tp} What should the ego do next?"` (L535). Speed `round(speed, 1)` (L437). `prompt_tp = "Target waypoint: <TARGET_POINT><TARGET_POINT>."` (L486), with values `[tp, tp_next]` (L479). Placeholder embeddings come from `WaypointInputAdaptor` (MLP 2→256→512→hidden; `models/adaptors/adaptors.py` L64-93, built in `models/driving.py` L91-96) and are spliced in at `internvl2_model.py` L53-91. **No past ego trajectory is input**, and `hist_len=1` (`config.py` L61). **Note:** `DrivingInput.vehicle_speed` and `DrivingInput.target_point` (agent L661-662) are never read by `DrivingModel.forward`, so speed reaches the model **only as prompt text**. |
| F4 | **Confirmed (detailed in §2)** | `models/driving.py` · `DrivingModel.forward` L131-176. |
| F5 | **Confirmed** | `pred_speed_wps, pred_route, language = self.model(model_input)` (agent L684; return at `driving.py` L187). `DrivingAdaptor` (`adaptors.py` L96-180): **N_p = 20** route queries (L111), **N_w = 10** 2-D speed-waypoint queries (L128, hardcoded), in the order route then speed_wps (L120, L136). Heads output deltas that are cumulatively summed (L175). Path labels are 1 m equally spaced starting at the origin (`driving.py::equal_spacing_route` L330-342; `dataset_base.py::load_route` L419-442). Speed waypoints are 0.25 s apart (20 Hz CARLA ÷ `data_save_freq` 5; `team_code/config_simlingo.py` L12, L18), giving a 2.5 s horizon. (The code comments saying "0.2s apart" are out of date.) |
| F6 | **Corrected** | The conversation lists the assistant text `"Waypoints:"` (L575), but the template appends the assistant turn as **`None`** (L619; the prefill line L618 is commented out). So there is **no prefill**: the model generates directly after `<|im_start|>assistant\n`. The training question template does the same (`utils/internvl2_utils.py` L149). The system prompt is stripped (agent L630-631, training L157-159). Template: `internlm2-chat` (L612/615). |
| F7 | **Confirmed** | `torch.backends.cuda.matmul.allow_tf32 = True`, `cudnn.benchmark = True`, `cudnn.deterministic = False`, `cudnn.allow_tf32 = True` (L50-53). The model is instantiated under `torch.set_default_dtype(torch.bfloat16)` (L164) and images are cast with `.bfloat16()` (L657). |
| F8 | **Confirmed** | Commentary records (3 files extracted from `commentary_…VehicleTurningRoute_chunk_001`) have keys `cause_object, cause_object_string, cause_object_visible_in_image, commentary, commentary_template, image, placeholder, scenario_name`. `placeholder` maps `<OBJECT>` / `<DISTANCE>` to strings. Augmented templates live under `data/augmented_templates/`. Generation code is in `dataset_generation/language_labels/`. |
| F9 | **Confirmed** | `team_code/config_simlingo.py` L7 `eval_route_as = 'target_point'`, L9 `use_cot = True`. Training used `route_as: target_point_command` (a random choice between a target-point prompt and a command prompt; `dataset_base.py::get_navigational_conditioning` L484+), so the target-point prompt is in-distribution. |

## 2. Where commentary ends and action queries begin; teacher forcing

Inference path (`models/driving.py::DrivingModel.forward`):

1. L119-128: `self.adaptors(example, inference=True)` embeds the prompt ids (`prompt_inference` = question only, assistant turn open). `replace_placeholder_tokens` then writes ViT features into the 512 `<IMG_CONTEXT>` slots and target-point MLP embeddings into the 2 `<TARGET_POINT>` slots, giving `input_embeds_all`.
2. L144-152: `self.language_model.greedy_sample(...)` (`models/language_model/llm.py` L178-250), argmax with `max_new_tokens=100` and `eos = tokenizer.eos_token_id`. **There is no KV cache**: each step re-runs the full sequence (L218). It returns `sampled_tokens` and `input_embeds` = prompt embeds + embeddings of every generated token, **including the EOS token** (it is appended at L234 before the EOS check at L244). **Commentary generation ends here.**
3. L154-155: **action queries appended**: `inputs_driving = self.adaptors.driving(driving_input)` gives 30 learned queries (20 route + 10 speed), then `torch.cat((input_embeds, queries), dim=1)`.
4. L156: one full forward `self.language_model.forward(input_embed_concat)` with no attention mask. L160-162: the last 30 hidden states go to `adaptors.driving.get_predictions`.
5. L176: `language = tokenizer.batch_decode(sampled_tokens, skip_special_tokens=True)`. This drops EOS.

**Teacher forcing a commentary string through the same path** (a wrapper that reuses the model's own modules; `third_party` is never edited):

- Run step 1 unchanged.
- `ids = tokenizer(commentary, add_special_tokens=False).input_ids + [eos]`, then `emb = adaptors.language.embed_tokens(ids)` (the same matrix `greedy_sample` uses via `input_embed_matrix`).
- `cat(prompt_embeds, emb, driving_queries)`, then `language_model.forward` exactly as at L156, then `get_predictions` on the last 30 positions.
- Because step 4 of generation is this same single full forward, re-injecting the **same token ids** repeats the **identical computation**. The injection check should therefore be bit-exact, even in bf16, given deterministic kernels.
- The real risks are at the **string level**:
  - Re-tokenising the decoded string may not reproduce the sampled ids.
  - EOS must be re-appended.
  - Generations that hit the 100-token limit have no EOS.
- The harness will therefore report an id-level pass and a string-level pass separately, and flag truncated generations.

## 3. Waypoint counts and ego-frame convention

- **N_p = 20** path waypoints (1 m spacing), **N_w = 10** speed waypoints (0.25 s spacing, 2-D positions in metres).
- Ego frame: **x = forward, y = right** (CARLA's left-handed frame; `team_code/transfuser_utils.py::inverse_conversion_2d` L133-144 and `preprocess_compass` L147-160). Evidence from the data:
  - Route points start at about (2.5, 0).
  - A lead car "to the front" sits at (11.05, 0.23).
  - A "Turn left" frame with command 1 has `tp_y = -11.22`.
- **So "left" means y < 0.** For the follow-through rule, left means `y_end < -0.5 m` and right means `y_end > +0.5 m`.

## 4. Do `measurements/*.json.gz` fields match the agent's inference inputs?

Checked on 3 measurement files extracted from `data_…VehicleTurningRoute_chunk_002` (only these files were extracted; archive sizes and mtimes are unchanged) and one tier0 file:

| Field | Dataset | Agent at inference | Match |
|---|---|---|---|
| `speed` | raw float (5.02, 6.09, 7.79) | speedometer, then `round(.,1)` into the text (L437) | Yes. Use `round(speed,1)`, which is what the training loader does (`dataset_driving.py` L70). |
| `target_point` | ego frame, e.g. [9.70, -0.01] | `inverse_conversion_2d(tp, gps, compass)` (L463) | Yes, same frame. It goes into `<TARGET_POINT>` #1. |
| `target_point_next` | ego frame, e.g. [23.60, 18.51] | the same conversion (L465) | Yes. It goes into `<TARGET_POINT>` #2. |
| `route` | 40 points, 1 m spacing, ego frame | not a model input when `eval_route_as='target_point'` | Label only (used for expert-GT ADE). |
| `augmentation_translation/rotation` | present | n/a | Applies only to `rgb_augmented/`. The audit uses `rgb/`, so the target points are not augmented. |

All 3 frames match `phase0_sample_1000.csv` exactly (speed, tp_x/tp_y, tpn_x/tpn_y, command).

## 5. Remaining runtime checks (workstation)

- `.hydra/config.yaml` of the checkpoint: `use_global_img`, `speed_wps_mode: 2d`, `predict_route_as_wps: True`.
- The HF config gives `downsample_ratio = 0.5`. Also check that `tokenizer.eos_token_id` is the token that ends commentary (expected `<|im_end|>`).
- Check that the 512 `<IMG_CONTEXT>` tokens precede the prompt text, so speed-text edits do not shift the vision positions.
