# M3: dynamic budget policy (PPO + command-aware corridor): definitions and decisions

Owner: Member 3 (Moamen A. Fouad Ali). Branch `m3/ppo-corridor`. Scope from the updated plan
("DriveSPLIT Project Plan & Team Division", updated):

> **Goal.** Train the splitting policy so token allocation adapts to target budget rho, ego speed,
> and the navigation command without retraining per budget or leaking HD maps.
> **Work.** (1) vision-only spatial prior from v_ego and command direction (no HD-map exit projection
> at inference); (2) condition M2's decision head on (rho, v_ego, command_emb) while sampling random
> rho in [0.35, 0.85]; (3) PPO with the Lagrangian dual update lambda <- [lambda + eta (P_bar - rho)]_+
> with ViT and LLM frozen; (4) tune eta_lambda and the clip ratio.
> **Metrics.** Budget control error |P_bar - rho|; fine-token recall on small hazards; offline
> waypoint ADE / FDE across rho in {0.7, 0.5, 0.35}.
> **Baseline target.** Budget error < 3 % for all target rho; beat uniform resizing and
> pixel-entropy (APT) on small-hazard recall by >= 8 points at rho = 0.50.

Evidence tags as in the team documents: **[Verified]** checked against code or run here;
**[Needs GPU]** implemented and tested on CPU stand-ins, number pending the workstation;
**[Needs Check]** an assumption to confirm on real data.

## Module map

| File | Role |
|---|---|
| `drivesplit/policy/geometry.py` | SimLingo camera, crop, 56 / 28 px grids, M2 and M5 index orders |
| `drivesplit/policy/command_prior.py` | vision-only prior from speed and command (work item 1) |
| `drivesplit/policy/corridor_projector.py` | route-only corridor (Phase-2 ablation), same geometry |
| `drivesplit/policy/conditioning.py` | M2 head + command / kinematic conditioning (work item 2) |
| `drivesplit/policy/budget_policy.py` | actor-critic over regions, decision modes, region encoders |
| `drivesplit/policy/token_assembly.py` | mixed 28 / 56 px tokens from a keep mask, M2 order |
| `drivesplit/policy/ppo_lagrangian.py`, `trainer.py` | PPO + Lagrangian (work item 3) |
| `scripts/m3_tune_dual.py` | eta_lambda / clip / dual-form tuning (work item 4) |
| `drivesplit/policy/rewards.py` | SimLingo waypoint-drift reward (GPU), synthetic task (CPU) |
| `drivesplit/policy/hazards.py`, `metrics.py`, `baselines.py`, `evaluate.py` | the three metrics, baselines, CIs |
| `drivesplit/policy/m5_bridge.py` | policy merges inside M5's SimLingo harness |
| `drivesplit/policy/drivesplit_model.py` | registered `vision.method: drivesplit` (Integration Rule 1) |
| `drivesplit/policy/run_train.py`, `run_eval.py` | CLIs; `docs/m3/runbook.md` for the commands |

## Decisions

### D.1 Camera geometry follows SimLingo, not the Phase-0 stub [Verified]

Source: SimLingo at the pinned commit `743b243`. `team_code/config_simlingo.py` L55-60: camera at
`(-1.5, 0.0, 2.0)` m, no rotation, 1024 x 512, FOV 110 deg. `dataset_base.py` L467 keeps the top
`int(H - (H * 4.8) // 16) = 359` rows; `dynamic_preprocess` resizes 1024 x 359 to 896 x 448 (aspect
not preserved) and cuts two 448 tiles, left first. The Phase-0 corridor used `(1.3, 0.0, 2.3)` (a
TransFuser rig) and the uncropped 512-row image, which misplaces every projected point; both are
corrected in `config.yaml` (`policy.corridor.cam_pos_xyz`) and in code.
Check: `tests/policy/test_geometry.py::test_projection_matches_simlingo_label_code` compares the
projection with SimLingo's own label code (`cv2.projectPoints` with `tvec = (0, 2.0, 1.5)`) on 200
random points (exact). Consequence: the horizon sits at 71 % of the cropped height (row 5.7 of 8),
the road is visible from about 5.5 m ahead, so the useful prior lives in rows 4-7.

### D.2 Vision-only command / speed prior [Verified]

Inputs allowed at inference: ego speed, SimLingo's navigation command (1 left, 2 right, 3 straight,
4 follow the road, 5 / 6 lane change left / right) and the distance-to-command that SimLingo already
writes in its prompt (`int(|target point|)`, `dataset_base.py` L503-504). No map, lane graph or exit
geometry. Construction: stopping look-ahead `v t_react + v^2 / 2 a_max + margin` clamped to
[12, 60] m; a centre path per command (straight, quarter arc of radius 9 m after the junction,
smooth 3.5 m lane shift); obstacle band 0-2 m, traffic-light band 3-6 m from 12 m out; junction
commands add a cross-traffic band; rasterised with SimLingo's camera, one-cell dilation, scaled to
max 1. Tested properties: road band present, sky empty, left / right mirror images, a turn moves mass
to its side, far junctions (> 60 m) fall back to the corridor. Results are cached on
(speed to 0.1 m/s, command, distance in metres), the resolution of SimLingo's prompt.

### D.3 M2's head cannot localise a per-region prior; M3 wraps it [Verified]

M2's `SplitDecisionHead` turns `[rho, v_ego / 30, prior_i]` into conditioning tokens and lets region
tokens cross-attend to them. Neither stream has a position, so the head is permutation-equivariant:
a region cannot tell which conditioning token is its own, and the corridor prior acts only as a set
statistic (`test_m2_head_is_permutation_equivariant_but_wrapper_is_not`). `CommandConditionedDecisionHead`
keeps M2's modules and weights and adds, zero-initialised: `query_cond` (`[rho, v, prior_i,
fourier(row, col)]` into each region's own query) and `cmd_emb` (command embedding, ids 0-6, added
to both streams). At initialisation its output equals M2's head exactly, for both the main-branch stub
(1.42 M parameters) and the M2-branch head (1.126 M), max |diff| = 0.0, so M2's warm-started weights
are a valid starting point. This is a message for M2 (below), not a change to M2's file.

### D.4 Action space and budget [Verified]

Under M2's quadtree (`selection.py`) a budget rho <= 1 merges 2 x 2 groups of 28 px tokens into one
56 px token. With N = 128 super regions, realised `rho = (N + 3 n_kept) / 512`, lattice step 3/512.
The policy decides keep / merge per region (Bernoulli). `geometry.kept_for_budget` is
`n_regions - drivesplit.budget.merge_count(...)`, the single budget rule every member uses
(DECISIONS D5c): rho = 0.85 / 0.70 / 0.50 / 0.35 gives 434 / 359 / 257 / 179 LLM tokens. `token_assembly.assemble_from_keep_mask` emits tokens in M2's order and metadata; for the
same mask it equals M2's `select_multiscale_quadtree` bit for bit at k = 0, 1, 37, 90, 128 (checked
against the `m2-patchifier` branch; the test runs automatically once that branch is merged).

### D.5 Budget-aware offset and decision modes [Verified]

Logits get `logit(q(rho))` added, `q(rho) = (512 rho - N) / 3N` the kept fraction that meets rho, so
an untrained policy already spends rho on average (realised 0.520 at target 0.50 in
`check_interface.py`, where the Phase-0 module returned 1.000 for any rho). Decision modes:
`expected` keeps the `round(sum p)` most probable regions (dynamic per frame; its mean is what the
Lagrangian controls, so the budget metric is measured here); `exact` keeps exactly M2's lattice
count (matched-budget comparisons, M5's audit); `threshold` (p > 0.5) is reported only, because an
uncertain policy with all p ~ q < 0.5 would keep nothing.

### D.6 Budget-indexed Lagrangian; dual form and step size from tuning [Verified on synthetic; Needs GPU]

rho is sampled per frame. With one scalar lambda the penalty `-lambda (rho_real - rho)` differs between
targets only by a constant, so the policy gets no signal to follow the rho it is conditioned on.
`BinnedLagrangian` keeps one multiplier per rho bin (10 bins over [0.35, 0.85], linear interpolation)
and applies the plan's update per bin with that bin's own `P_bar - rho`. An optional augmented term
`-(c/2)(rho_real - rho)^2` is available (c = 0 by default).

Tuning (work item 4) on synthetic scenes, 120 updates, held-out frames, 17 settings:
`docs/m3/verification/dual_tuning.md` (table), `dual_tuning_curves.png` (training curves).

* The plan as written (`[.]_+`, eta = 0.05) fails the budget target: error 0.353 / 0.170 / 0.030 at
  rho = 0.70 / 0.50 / 0.35. The one-sided update can only push spending down, and once the task is
  served by fewer tokens nothing pushes it back up, so the policy under-spends (signed error -0.26).
* A larger integral step alone does not fix it. Two-sided multipliers with eta = 0.5-2 oscillate
  (period about 45 updates, amplitude about +-0.1): the policy reacts faster than the integral-only
  dual, the textbook failure that PID Lagrangian methods address (Stooke, Achiam and Abbeel, ICML
  2020). Changing the clip ratio alone (0.1, 0.3) does not stop it either.
* Adding the augmented term (a per-sample proportional term) settles it: eta = 1 with c = 2 / 5 / 10
  all pass, best at c = 10 (0.0010 / 0.0010 / 0.0005). The proportional term alone is not enough
  (eta = 0.05, c = 5 fails), so both parts are needed. Clip 0.2 is best (0.3 tips rho = 0.35 to
  0.0302).
* The plan's one-sided form also passes once eta = 1 and c = 5 or 10 are used (worst 0.0144 / 0.0152,
  under-spending at rho = 0.7), and stays available with `policy.dual_mode=inequality`.

**Adopted defaults** (`config.yaml: policy`): `dual_mode: equality`, `lagrangian_eta: 1.0`,
`augmented_coef: 10.0`, `ppo_clip_eps: 0.2`. Deviation from the plan, logged here: the multiplier
may go negative (a budget can be under-spent as well as over-spent, and the metric is two-sided)
and the augmented term is on. On SimLingo more tokens almost always reduce waypoint drift, so the
constraint is active and both forms should coincide; the workstation run re-checks this.

### D.7 Single-step PPO with per-region ratios [Verified]

One frame is one decision (contextual bandit): the return is the reward, so `gamma` and `gae_lambda`
are unused (kept in config for compatibility). The action has 128 factors; the joint likelihood ratio
leaves the clip range after tiny updates, so the clipped surrogate is applied per region with the
frame's advantage (as per-token PPO), with a per-region KL early stop (`target_kl` 0.02, stop at 1.5x).
Advantages: `R - V(s)`, normalised per rollout. Only the decision head and the critic train; the
region encoder, ViT and LLM are frozen (plan item 3; tested).

### D.8 Small-hazard ground truth from SimLingo's boxes [Lights corrected on real frames; walkers Need Check]

`team_code/data_agent.py` writes `boxes/NNNN.json.gz` per frame. Classes used: `walker`,
`traffic_light_vqa` (the light actor; `traffic_light` entries are trigger volumes on the road),
`stop_sign_vqa`. Boxes are projected with SimLingo's own label convention (bottom-anchored) except
walkers, whose CARLA origin is the box centre. Walkers with zero LiDAR hits are dropped as occluded.
A hazard is small when its projected box covers at most 56 x 56 canvas pixels (what one merge can
erase). Recall: a hazard counts when >= 50 % of its box area stays in kept regions; the mean share is
reported too.

**First workstation check (2026-12-22, `m3_geometry_check.png`, 8 frames of
OppositeVehicleRunningRedLight, commit 81b3ff2).** Grid and crop line up with the image and the prior's
road band lies on the road. Every traffic-light box (SimLingo's bottom-anchored convention) covered
the pole from the ground up and the light head sat directly above it: the data agent saves the actor
origin (pole foot) and `bounding_box.extent`, not `bounding_box.location`. Measured on the four
unoccluded lights, the housing spans about `z in [2.05, 3.15] * extent_z`. Light boxes are now placed
on that band, `hazards.light_head_ez = [2.0, 3.2]` (null restores SimLingo's box), so recall counts the
head the model has to see instead of the pole. The overlay now draws SimLingo's box too (thin) and by
default picks frames with pedestrians and small lights across scenarios: the first sheet had no
pedestrian, so the walker anchoring is still unchecked, and no stop sign either (the phase-0 sample has
only signalized-junction scenarios; stop signs keep SimLingo's convention until checked).

### D.9 Synthetic scenes are a mechanics check only [Verified]

`synthetic.py` draws road, distractor textures and hazards on SimLingo's canvas with the same camera,
so the PPO-Lagrangian loop, the budget control and the metrics can be exercised on a CPU. Synthetic
numbers are labelled as such everywhere (`eval_summary.md`, log notes) and are never reported as
driving results.

### D.10 Real-model evaluation path: post-ViT emulation through M5 [Verified on tiny SimLingo; Needs GPU]

M2's pre-ViT path is not yet wired into SimLingo end to end (M2 report 6.5). The policy is therefore
trained and evaluated on real SimLingo through M5's post-ViT emulation: SimLingo's ViT runs unchanged
and the merged 2 x 2 LLM-token blocks are averaged (`random_split.merge_tokens`). One merged block is
exactly one policy region (`canvas_to_tile_major`, tested against `merge_tokens`). This measures
selection quality on the real model, not ViT compute savings (M2 / M6 own those).

### D.11 Reward [Needs GPU]

`R_task = -(w_p ADE(q_p) + w_w ADE(q_w))` of SimLingo under the policy's merges against dense SimLingo
on the same frame (the plan's offline drift metric as a reward). Default `teacher_forced`: dense
SimLingo's own commentary ids are fed and one forward gives the action (cheap; isolates the visual
effect on the action). `generate` lets the compressed model write its own commentary (closer to
deployment, about 100x slower). Dense rollouts and region tokens are cached per frame.

### D.12 Navigation input of the shared interface [Open: team decision]

The updated plan names the third argument `command`; `interfaces.py` (jointly governed) still says
`target_points`. `DriveSPLITVision` accepts both: an integer tensor is a command, a float `[B, K, 2]`
tensor is target points (distance taken from the first point, route-only prior with
`policy.prior_mode=route`), and a `command=` keyword. Renaming the contract is left to the team.

## Verification so far

CPU, synthetic scenes (mechanics only): `docs/m3/verification/dual_tuning.md` (17 settings) and
`docs/m3/verification/synthetic_3seeds_summary.md` (adopted settings, seeds 42 / 43 / 44, 300 updates):
budget error <= 0.016 at every target on every seed; at rho = 0.5 the policy beats the best of uniform /
APT by 10.3-10.6 points (CI lower bound > 8 on every seed). Real SimLingo: pending the workstation
(`docs/m3/runbook.md`).

## Metrics (section M)

* Budget control error at rho: `|P_bar - rho|`, `P_bar` the mean realised budget over the evaluation
  frames in `expected` mode; also the mean per-frame |error| and its 95th percentile.
* Small-hazard fine recall: share of small hazards with >= 50 % of their box area kept at 28 px;
  frame-bootstrap 95 % CI (10,000 resamples); paired bootstrap for policy minus baseline.
* Waypoint drift: ADE / FDE of path (`q_p`, 20 points) and speed waypoints (`q_w`, 10 points) against
  dense SimLingo on the same frame, mean with bootstrap CI, per method and rho.
* Baselines at matched budget: uniform (bit-reversed Morton order), APT (M4's canonical rule,
  DECISIONS D5b: `calibration.reduction.block_entropy` on the ViT tiles with
  `calibration.baselines.apt_entropy_bins` bins, the `merge_count` lowest-entropy blocks merged, ties
  to the lower tile-major index; `baselines.apt_keep` equals `apt_reduce`'s merge mask exactly),
  random, prior-only.
* D3b ablation (DECISIONS section 4.1), at rho = 0.5: `policy_exact_no_distance` and `prior_no_distance`,
  the same frames with the prior built without SimLingo's "in N meter" (junction at the 20 m fallback).
  Both are paired against `policy_exact`, so the recall / drift difference is what the distance string
  contributes. Config `policy.eval.ablations` / `ablation_rhos`; `run_eval --no-ablations` skips them.

### D.13 Pre-ViT backend and region encoder (FU-3 / FU-4) [Verified on CPU]

* `drivesplit/vision/previt_backend.py::build_backend(base=, cfg=, checkpoint_path=)` is the factory
  for `calibration.final.split_backend_factory`. Its `select_mask` runs the policy in `exact` mode and
  returns M4's `merged_mask` (bool `(128,)`, tile-major, True = merged, exactly `merge_count` True).
  `command=None` is route-only SPLIT (command id 0, route prior through the target points); otherwise
  the command prior at SimLingo's prompt distance `int(|tp|)`. Ranking is a stable sort on CPU, so the
  mask does not depend on `frame_id`, `seed` or `salt`. `encode` calls M2's
  `sparse_encoder.encode_previt` (DECISIONS section 2.4) and raises `NotImplementedError` until it lands.
* Region encoder `coarse28_mean`: per region, the mean of its four `E_c` tokens
  (`patch_embedding(avg_pool2d(x, 2))` + 2 x 2 pooled positions), i.e. the exact tokens the pre-ViT
  encoder feeds the ViT for a merged region. Frozen, rebuilt from SimLingo, never saved in the
  checkpoint. It replaces `m2_internvit`.
* The final policy is trained and evaluated through M4's `DriveSplitAdapter` with this backend;
  `m5_bridge` (post-ViT averaging) remains as one ablation row.
* Tests: `tests/policy/test_fu4_previt.py` (APT equals `apt_reduce` on the whole lattice, E_c checked
  against the DECISIONS formula, mask contract, conditioning, and an end-to-end run through
  `build_m4_adapter("drivesplit" | "split_route_only")` on M5's tiny SimLingo).

## Messages to teammates

* **M2:** your `SplitDecisionHead` is permutation-equivariant over regions (D.3). M3 wraps it without
  editing your file and loads your warm-started weights unchanged; if you change the head, keep
  `in_proj`, `cond_mlp`, `cross_attn`, `out_head`. Per DECISIONS D1 the policy now reads
  `coarse28_mean` (the `E_c` tokens of section 2.4), so it no longer needs your 56 px embedder; FU-3
  needs your `encode_previt`, which `previt_backend.encode` calls. Merge check (M2 branch
  `vision/` copied onto the M3 branch, CPU): M3's tests pass, M3's token assembly equals your
  `select_multiscale_quadtree` bit for bit, and `check_interface.py` passes with `drivesplit` on your
  `MultiScaleSplitVision`. Unrelated to M3: `tests/test_m2_multiscale_embeddings.py::
  test_dense_14_path_matches_original_and_reference` fails on your own branch too (the fake vision
  model in the test has no `.encoder`).
* **M4:** the APT selector in `policy/baselines.py` now calls your `block_entropy` and reproduces
  `apt_reduce`'s merge mask exactly (D5b); M3's own entropy copy is deleted.
* **M5:** `m5_bridge.m5_cell_adapter_factory(policy)` plugs the policy into `run_grid.main`; `free_mask`
  re-runs the policy on the intervened input. Adding `"m3_policy"` to `grid.MODELS` would label rows
  properly (one-line change on your side).
* **M6:** M3 trains on M5's extracted frames until `SimLingoOfflineDataset.__getitem__` exists; boxes
  are extracted with `scripts/m3_extract_boxes.py` next to M5's frames.
