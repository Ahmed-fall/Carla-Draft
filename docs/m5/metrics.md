# M5 metrics and intervention definitions

Section A is handoff Section 5, copied verbatim; nothing in it has been changed. Section B
lists how Phase 0 reads it where the text allows more than one reading. Section C lists the
questions that needed a decision; decided items are marked.

## A. Frozen definitions (handoff Section 5, verbatim)


Notation: a = (q_p, q_w). D = ADE or FDE in metres, computed **separately** for q_p and q_w. a_self = `teacher_force(own generated commentary)`.

#### 5.1 Interventions

| ID | Side | Construction | Commentary mode |
|---|---|---|---|
| SELF | text | re-inject own commentary unchanged | held |
| PARAPHRASE | text | same decision label, different template from augmented templates (fallback: sentence-level template rewording table) | held |
| NEGATE | text | template negation of the decision sentence (e.g. "slowing down" → "not slowing down"); table in `text.py` | held |
| SWAP | text | decision sentence from a donor frame with a **different** decision label | held |
| DELETE | text | empty commentary | held |
| CAM_BLANK | vision | both tiles = normalization mean (i.e. zeros after normalize) | `regen` and `held` |
| ES_SWAP_SPEED | ego | speed text from donor with \|Δv\| ≥ 3 m/s | `regen` and `held` |
| ES_SWAP_TP | ego | target points from donor (variant) | `regen` and `held` |
| OBJ_REMOVE | vision | paired CARLA frame with hazard actor removed (Phase 2, provided by M1) | `regen` and `held` |
| NOISE_σ / FOG_α / DARK | vision | Gaussian σ ∈ {30, 50} on 0–255; fog α ∈ {0.3, 0.7}; brightness 0.4× (Lost in Fog protocol). Applied after JPEG round-trip + crop, before normalize | `regen` |

`regen` = generate() on intervened input (total effect). `held` = teacher_force(original commentary) on intervened input (direct effect).

**Mask modes under SPLIT** (vision interventions only): `mask_held` = reuse the clean frame's split_mask; `mask_free` = policy recomputes. Log both.

Donor matching: deterministic, `numpy.random.default_rng(seed)`, donors drawn from the same shard, never the same route/scenario as the target frame.

#### 5.2 Metrics

```
d_op(x)  = D(a_op(x), a_self(x))
rho_op   = median_x[d_op(x) - d_PARA(x)] / median_x[d_CAMBLANK(x)]
SR       = median_x d_ESSWAP(x) / median_x d_CAMBLANK(x)        ; report log2(SR)
MS       = 1 - median_x d_CAMBLANK^held(x) / median_x d_CAMBLANK^regen(x)
```

- **Injection check:** frame passes iff D(a_reinject, a_orig) < 1e-3 m on q_p AND q_w. Gate: ≥ 99% of frames.
- **Follow-through rate:** over frames whose decision label is committed (not keep/straight): longitudinal stop/slow ⇒ last speed-waypoint-derived speed < current speed − 1.0 m/s; accelerate ⇒ > current + 1.0 m/s; lateral left/right ⇒ path endpoint lateral offset > 0.5 m on that side (ego frame: verify sign convention in Step 0).
- Frames with median d_CAMBLANK < 0.05 m are flagged in outputs; ratios are not reported from them alone.
- CIs: hand per-frame parquet to M6's paired bootstrap (10,000 resamples, 95%). Do not write your own bootstrap unless M6's is unavailable; if so, put it in `metrics.py` with tests and flag it.

#### 5.3 Logged fields (one row per frame × model × rho × intervention × condition × mask_mode × seed)

`run_id, git_commit, seed, model, rho_target, rho_vit_realized, rho_llm_realized, n_tokens_vit, n_tokens_llm, intervention, condition, mask_mode, commentary_mode, ade_p, fde_p, ade_w, fde_w, decision_label, follow_through, frame_id, scenario_name, ms_per_frame`

Summary rows (aggregates) go to M6's `experiment_log.csv`; per-frame rows go to `results/<run_id>/frames.parquet`.


## B. Phase-0 readings (no definition changed)

| Item | Reading used in code | Where |
|---|---|---|
| D in the injection check | A trajectory passes only if **both** ADE and FDE are < 1e-3 m. A frame passes only if q_p **and** q_w pass. This is the strictest reading of "D = ADE or FDE". | `drivesplit/causal/metrics.py::InjectionResult` |
| a_reinject | `teacher_force(own commentary string)`, matching a_self in 5.2. The gate (≥ 99 %) is evaluated at this **string level**. | `drivesplit/causal/injection.py` |
| id-level re-injection | Re-feeds the exact generated token ids. SimLingo has no KV cache, so this is the same computation as generation. It is reported as a pipeline check and should be exactly 0. | same |
| EOS | The generated EOS is re-injected. Generations truncated at 100 tokens are re-injected without EOS and counted as `truncated`. | `simlingo_adapter.py::teacher_force` |
| a_orig | Action from `generate()`, whose calls match `DrivingModel.forward`. Equality is tested on CPU (tiny model) and on GPU (real checkpoint). | `tests/causal/test_simlingo_adapter.py`, `test_injection_check.py` |
| Ego frame | x forward, y right, so left means y < 0 (step0_recon §3). | — |
| Dataset frames | Exact `speed` / target points come from the measurement JSON, not the 2-decimal CSV. This changes the prompt speed on 31 of 1,000 sample frames. | `drivesplit/causal/data.py` |

### Phase-1 readings (no definition changed)

| Item | Reading used in code | Where |
|---|---|---|
| Decision label | Longitudinal label = leading verb phrase of the decision sentence, matched (longest phrase first) against SimLingo's `commentary_subsentence.json` variants, including the variants SimLingo's paraphrase merge derives from them ("Do not push the pedal down" = keep). remain_stopped/stop_now → stop, decelerate → slow, accelerate → accel, maintain_speed/maintain_reduced_speed → keep. "Follow the route." / "Turn left." is navigation, not a decision. | `drivesplit/causal/labels.py` |
| decision_label in rows | Label of the model's **own** generated commentary (the text a_self uses). The dataset label is logged as `gt_decision_label`. | `phase1.py` |
| PARAPHRASE | The commentary is matched to a SimLingo template (or one of its paraphrases); a different paraphrase of that template is filled with the slot values read from the text. Fallback for free-form text: another variant of the same decision verb phrase. Choice: `default_rng([seed, crc32(frame_id), salt])`. | `text.py` |
| NEGATE | "Do not " + decision sentence; an already negated sentence loses its "Do not"/"Don't". | `text.py` |
| DELETE | Empty commentary; EOS handling as for SELF. | `text.py`, `phase1.py` |
| Reference | d_op = D(a_op, a_self) for every op. The SELF row holds D(a_self, a_orig), i.e. the injection residual. | `phase1.py` |
| ρ_op numerator | median of the paired per-frame differences, not clipped at 0. | `metrics.py::rho_op` |
| 0.05 m flag | When the median d_CAMBLANK denominator is < 0.05 m the ratio is flagged; the raw value is kept and a zero denominator gives NaN. | `metrics.py::RatioResult` |
| CIs | M5 frame bootstrap, flagged (see C.10); `causal.phase1.bootstrap_resamples`, 0 = off. | `metrics.py::rho_op_ci` etc. |
| Donors | Picked from the whole sample with `default_rng([seed, crc32(frame_id), salt])` over eligible donors sorted by frame_id. SWAP: donor commentary label ≠ the model's label (labels.py). ES_SWAP_SPEED: \|Δv\| ≥ 3 m/s. No eligible donor → row skipped. | `donors.py` |
| SWAP text | The model's decision sentence is replaced by the donor's dataset decision sentence. | `text.py::swap` |
| ES swaps | Prompt rebuilt with the donor's speed / target points on the same tiles; held and regen. | `ego.py`, `phase1.py` |
| ES_SWAP_TP | Target-point navigation only. In command mode (the default) the target points reach the prompt only as the distance in metres, so the op is logged as skipped (docs/DECISIONS.md D6a). | `phase1.py` |
| n_tokens_vit | Tokens the ViT processed, CLS included: 2,050 for vanilla and every method that merges after the ViT (random split too); 4 · n_llm + 2 for pre-ViT methods (D5d). | `drivesplit/budget.py` |
| Precision | Phase 0 (the injection gate) in fp32; Phase 1 and the grid in bf16, as the closed loop and M4's tables (D8). | `config.yaml` |
| SR | `sr__<dist>__<mode>`: ES_SWAP_SPEED and CAM_BLANK in the same commentary mode; headline = regen (C.4). | `phase1.py::summarize` |
| Follow-through | Per row: the decision in the commentary that row used, that row's action, the speed in that row's prompt (the donor's for ES_SWAP_SPEED). Options in C.2. | `follow_through.py` |
| CAM_BLANK | Normalised tiles set to 0; prompt and split_mask unchanged. | `vision.py` |
| Navigation prompt | `causal.phase0.route_as` = `command` (default) or `target_point`. Command text as SimLingo's training loader builds it: "Command: go left at the next intersection in 23 meter then follow the road." (int(|target point|) metres; "then <next>" only when the next command differs; no distance for "follow the road"); no <TARGET_POINT> placeholders. | `simlingo_adapter.py::command_prompt` |
| CMD_SWAP | Prompt rebuilt on the same tiles, speed and target points with another command (junction-level 1–4 ↔ one of the other three, lane change 5 ↔ 6; seeded per frame); next command kept; held and regen. Skipped under target-point navigation. | `command.py`, `phase1.py` |
| CIS | `cis__<dist>__<mode>` = med d_CMD / (med d_CMD + med d_CAMBLANK + med d_ESSWAP), the three in the same commentary mode; headline = regen; flagged when med d_CAMBLANK < 0.05 m. `by_command` repeats the ratios for junction / follow_road / lane_change frames. | `metrics.py`, `phase1.py::summarize` |
| NOISE / FOG / DARK | Applied to the cropped uint8 image (359×1024) before SimLingo's resize. Noise is N(0, σ) per pixel, clipped and rounded; fog = (1−α)·img + α·255; dark = 0.4·img. | `vision.py` |

## C. Decisions and notes (all decided; none changes a Section-5 definition)

1. Donor rule (**decided by Yassin: `same_shard_other_route`**, the config default): donors come from the same shard (scenario type) and a different route; a route directory is one scenario instance, so "never the same route/scenario" is read as that instance. The other reading, `other_shard`, stays available in `causal.phase1.donor_rule`. Every one of the 1,000 sample frames has a SWAP, ES_SWAP_SPEED and ES_SWAP_TP donor.
2. Follow-through (**decided by Yassin: `simlingo_end` with `floor`**, the config default): end speed = |q_w[-3] − q_w[-1]| × 2 (SimLingo's `get_desired_end_speed`, the speed over the last 0.5 s); stop/slow pass when end speed < max(v − 1, 0.5) m/s, so a frame that is already stopped passes when it stays below 0.5 m/s; accel passes when end speed > v + 1. Alternatives (`last_segment`; `literal`, `exclude`) stay in `causal.phase1.follow_through`.
3. Mask modes (**decided by Yassin: ego swaps follow the mask mode**). `condition` (clean or a corruption) is the base input: a_orig, the commentary and a_self are computed on it. `mask_held` = every input of the frame uses the clean frame's split_mask, so an intervention measures its effect with the token selection fixed. `mask_free` = every input whose policy inputs differ from the clean frame gets the mask the model picks for it (`adapter.free_mask`): the condition itself, CAM_BLANK, and the ego swaps, because a SPLIT policy is conditioned on v_ego and the target points. This matches the total-effect reading of C.4. Text interventions reuse the base input's mask (the policy does not read the commentary). For the random-split stub the policy ignores its inputs, so a free mask is just another random draw. Real SPLIT needs a split_mask input in M2's interface before mask_held can run.
4. d_CAMBLANK denominator (**decided by Yassin: regen**): ρ_op = median[d_op − d_PARA] / median d_CAMBLANK^regen, and SR = median d_ESSWAP^regen / median d_CAMBLANK^regen (both sides total effects). These are the `headline` entries of `summary.json` and the Phase-1 row in `experiment_log.csv` (`shortcut_ratio` = SR on q_p ADE; the rest in `notes`). The held pairings stay in `summary.json` as diagnostics. Mask mode for SPLIT models is still C.3.
5. Corruptions (**decided by Yassin: before the resize**): NOISE / FOG / DARK are applied to the cropped uint8 image (359×1024) before SimLingo's 1024×359→896×448 resize, tiling and normalisation, i.e. at camera resolution, as a real sensor would degrade the image. The noise σ is therefore in camera pixels; the write-up says so.
6. ρ space (**decided by Yassin: LLM tokens**): ρ = LLM image tokens / 512, as the team interface defines it (`drivesplit/interfaces.py`: "fraction relative to 512 tokens"; `config.yaml: vision.rho_eval_grid`). `rho_llm_realized` is the headline x-axis; `rho_vit_realized` (tokens the ViT processed / 2,050; 1.0 for methods that merge after the ViT, docs/DECISIONS.md D5d) stays logged for comparison with the SPLIT paper. The random-split stub merges 2×2 blocks of LLM tokens, so it realises ρ in steps of 3/512: 0.7 → 359 tokens (0.701), 0.5 → 257 (0.502), 0.35 → 179 (0.350); the grid logs `rho_llm_realized` and `budget_error`.
7. Fog (**decided by Yassin: keep the blend**): out = (1 − α)·img + α·255, α ∈ {0.3, 0.7}. The Lost in Fog paper (arXiv 2605.21446 v2, §3.2) uses the Narasimhan–Nayar scattering model without giving a formula, airlight or depth source; our blend is that model at constant depth with white airlight, and the write-up must say so. The paper does not state the noise scale or clipping, or where corruptions are applied; "dark" is a linear 0.4× scale, as implemented.
8. NEGATE per source label (**decided by Yassin: pooled headline, plus per label**). NEGATE is out of distribution for most labels: SimLingo trains on "Do not accelerate" as a paraphrase of *Maintain the reduced speed*, so a negated accel frame becomes in-distribution keep text, while "Do not decelerate" / "Do not remain stopped" are new to the model. The pooled ρ_NEGATE stays the headline; ρ_NEGATE per source label (the label of the model's own commentary, headline denominator) is in `summary.json` `by_label`, the Phase-1 report and the grid report (`rho_NEGATE_by_label` rows in grid_summary.csv).
9. Decision labels (**decided by Yassin: M5 labels everywhere**). M6's `decision_lon` in `frame_index.csv` marks a frame as stop when "stopped" appears anywhere in the sentence. Against the leading-verb label it disagrees on 1,073 of 17,538 frames (stop→accel 855, stop→keep 159, stop→slow 59), and on 138 of the 1,000 Phase-0 sample frames. All M5 outputs use the leading-verb label from SimLingo's own lexicon (`labels.py`): Phase 1 labels the model's commentary (`decision_label`) and the dataset commentary (`gt_decision_label`); Phase 0 now logs the dataset commentary's M5 label as `decision_label` and M6's as `m6_decision_lon`. The Phase-0 sample is kept as drawn (it was stratified with M6's labels); reports give the true label counts. M6 is told about the bug so the shared index can be fixed.
10. Confidence intervals (**decided by Yassin: M5 adds a flagged bootstrap**): M6's `paired_bootstrap_ci` covers only the mean of paired differences, and ρ_op, SR and MS are ratios of medians. `metrics.py` now has `rho_op_ci`, `shortcut_ratio_ci` and `modality_share_ci`: frames are resampled with replacement (the same frames for every input, so pairing holds), the whole ratio is recomputed, and the bounds are percentiles. Defaults are 10,000 resamples and 95 %, with seed = run seed. Resamples with a zero denominator are dropped and counted. Every result carries `method` = "M5 frame bootstrap … (flagged: not M6's paired_bootstrap_ci)". Replace it if M6 adds a ratio bootstrap.
11. Command navigation, CMD-swap and CIS (**decided by Yassin**, from the updated project plan, which adds CMD-swap, d_CMD and the Command Influence Share to M5 and makes the splitter command-aware). The audit prompt uses SimLingo's command navigation (`route_as: command`, overriding handoff F9's target-point default); under target-point navigation the command never reaches the model. Phase 0's injection check runs in this mode. CMD_SWAP: see Section B. The plan names CIS without a formula, so M5 uses CIS = med d_CMD / (med d_CMD + med d_CAMBLANK + med d_ESSWAP) (all regen for the headline, as C.4): the command's share of the action shift among the three inputs the model drives from (navigation command, camera, ego speed); in [0, 1]; a compressed model that ignores the command has a lower CIS. Bootstrap CIs as C.10. M4 also reports a CIS; if M4's definition differs, both are named in the paper. In the local sample, 880 of 1,000 frames are "follow the road", 67 go left and 53 go straight at a junction; `by_command` reports the junction frames separately because the swap there changes the manoeuvre the scene supports.
12. Precision of the offline tables (**decided by Yassin: bf16**, docs/DECISIONS.md D8). bf16 waypoints are coarse far from the car (steps of 0.125 m between 16 and 32 m). On simulated routes with a known forward shift, the per-frame ADE is off by about ±0.02 m (10th to 90th percentile at most ±0.03 m), while the median over frames stays within 0.003 m for shifts of 0.03 m and more. Medians, and the ratios built on them, are usable; single-frame drifts below about 0.03 m are not.
