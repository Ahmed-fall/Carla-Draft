# M4 design: command-adherence audit and matched-budget baselines

Member 4, DriveSPLIT. Branch `m4/logbias-baselines`. Date 2026-12-16.

## 1. Intent

Answer one question for the paper: **does visual token compression make SimLingo ignore its
navigation command?** And give every compression method (APT, LoFi, ToMe, Log-Bias, DriveSPLIT)
a fair, matched-budget comparison on the same frames, scored on both waypoint accuracy and
command sensitivity.

M4 owns (project plan §3, Member 4):
1. Setup Checks A–C on the SimLingo fork.
2. Offline command-swap audit (CSI, CIS), kinematic feasibility oracle D_feas, attention mass on
   command vs. visual tokens, on ~500 junction frames.
3. APT, LoFi/SVD-Prune and ToMe at matched budget on SimLingo, scored on waypoint L2 and CSI.
4. Patch-Area Log-Bias (+log k) as one controlled ablation row.

Deliverable (Phase 1 gate): one offline table and Pareto curves across ρ ∈ {0.7, 0.5, 0.35}:
ADE/FDE (vs. unpruned SimLingo), CSI, CIS, TFLOPs, KV-cache MB, attention mass on command tokens.
Phase 2 adds the commitment gap D50 − D_feas (D50 from M1's junction suite).

## 2. Goals, non-goals, anti-goals

**Goals**
- Baselines run on the **real** SimLingo checkpoint, through M5's `AuditModel` protocol, so M5's
  causal harness can audit them without changes.
- Every number is reproducible from config + seed and logged to `results/experiment_log.csv`.
- Everything that does not need the GPU is unit-tested on CPU (the repo's existing pattern:
  tiny fake models in `tests/causal/simlingo_fakes.py`).

**Non-goals**
- No retraining. LoRA alignment (`calibration.lora_alignment`) stays off; the plan defers it
  unless Phase 0 shows vanilla SimLingo fails in command mode.
- No closed-loop CARLA runs (M1). No pre-ViT patch splitting (M2/M3).
- No ToMe inside the ViT blocks (see §4).

**Anti-goals** (failure even if the code works)
- A second, different CIS. M5's CIS is reused, not redefined.
- Baselines that beat DriveSPLIT because they were tuned and DriveSPLIT wasn't, or vice versa.
  All methods see the same frames, seeds, ρ grid and token-counting rule.
- Comparing at mismatched budgets: realised ρ is logged and must be within one merge unit of
  the target.

## 3. Constraints

- Laptop: RTX 3060 12 GB, Windows. SimLingo inference ≈ 2 GB, fine. No flash-attn on Windows:
  the LLM runs with sdpa/eager.
- Pinned stack (requirements-m5.txt): Python 3.10, torch 2.2.0, transformers 4.46.3, SimLingo
  commit `743b243`. `third_party/` is never edited.
- Data: only the 2–3 shards M6 indexes (`frame_index.csv`, tagged by command and distance to
  junction). Never the full 600 GB set.
- ρ space = LLM image tokens / 512 (M5 decision C.6; team interface definition).
- Seeds 42, 43, 44. Windows `fcntl` gap in M6's logger (see §7).

## 4. Approaches considered

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| **A** | Baselines as subclasses of M5's `SimLingoAdapter` (like `RandomSplitAdapter`): run SimLingo's ViT unchanged, then reduce its 2 × 256 LLM image tokens before they are spliced into the prompt. | Real model, plugs straight into M5's harness and the M4 audit. Post-ViT, so APT/ToMe save LLM compute but no ViT compute; the paper must say so. | **Picked by Nour** |
| B | Implement inside the `BaseVisionModule` stubs (`drivesplit/calibration/baselines.py`). | Matches the README, but the stubs encode with a toy conv, not SimLingo; every baseline would need its own SimLingo wiring later. | Rejected |
| C | True pre-ViT APT and in-ViT ToMe (modify InternViT forward). | Faithful compute savings, but duplicates M2's packing work and touches the ViT. | Deferred; possible Phase 2 row if time allows |

The `BaseVisionModule` stubs stay registered (they keep `scripts/check_interface.py` green) and
are re-pointed at the same pure reduction functions as the adapters, so both paths compute
the same selection.

## 5. Design

### 5.1 Layout (all in M4's package `drivesplit/calibration/`)

```
drivesplit/calibration/
  reduction.py        pure token-reduction functions (CPU-testable, no SimLingo import)
  adapters.py         APTAdapter, LoFiAdapter, ToMeAdapter, LogBiasAdapter (SimLingoAdapter subclasses)
  log_bias.py         +log(k) attention bias injection into Qwen2 (extends area_log_bias.py)
  checks.py           Checks A–C
  junctions.py        junction-frame selection from M6's frame_index.csv
  oracle.py           kinematic feasibility oracle D_feas
  command_audit.py    CSI, CIS (via M5), adherence, attention mass; per-frame rows
  cost.py             analytic TFLOPs and KV-cache MB vs. token count
  run_m4.py           CLI: python -m drivesplit.calibration.run_m4 (grid, resume, logging)
scripts/m4_checks.py, scripts/m4_report.py
tests/calibration/... CPU tests with the existing SimLingo fakes
```

### 5.2 Token reduction (post-ViT, matched budget)

Input: `feats [n_tiles=2, 256, C]` (16 × 16 raster per tile, after pixel shuffle and `mlp1`),
the normalised tiles `[2, 3, 448, 448]`, target ρ. Output: kept tokens `[n_kept, C]` in raster
order and `area_k [n_kept]` (number of original LLM tokens each kept token stands for).
One LLM token covers a 28 × 28 px tile region (2 × 2 ViT patches).

- **APT (pixel entropy).** Score each 2 × 2 block of LLM tokens (56 × 56 px) by the Shannon
  entropy of its grayscale histogram (`calibration.baselines.apt_entropy_bins` = 16, computed on
  de-normalised 0–255 pixels). Merge the m lowest-entropy blocks into their mean (same 2 × 2
  structure and `merge_count` as M5's random-split stub, so APT vs. random is a clean
  comparison). area_k = 4 for merged, 1 otherwise. Ties broken by raster index.
- **LoFi / SVD-Prune (leverage scores).** Per frame, centre the 512 × C token matrix, take the
  top-r left singular vectors (`lofi_svd_rank` = 16), leverage = row norm² of U_r; keep the
  top-n by leverage, drop the rest. area_k = 1. SVD in fp32.
- **ToMe (bipartite soft matching), post-ViT.** Alternate tokens into sets A/B; for each A token
  find its most cosine-similar B token; merge the r most similar pairs by size-weighted mean;
  repeat until n_kept tokens. Track sizes exactly in area_k. Merged token sits at the raster
  position of its earliest member. Single shot on LLM tokens (ToMe's `tome_merge_layers`
  config key is unused in this approach and is removed or documented).

n_kept: APT uses `merge_count` (steps of 3 tokens, as random-split). LoFi and ToMe hit
`round(ρ·512)` exactly. Realised ρ and budget error are logged for all.

### 5.3 Patch-Area Log-Bias ablation

Add log(area_k) to the attention logits of every query on each **image key** position, in all
24 Qwen2 layers, during both commentary generation and the action-query forward. Implemented as
an additive 4-D float attention mask (causal mask + bias row) passed to the HF model with
sdpa/eager attention, so `third_party` is not edited. Applies only to methods whose area_k ≠ 1
(APT, ToMe, random-split, DriveSPLIT). One ablation row per method: with and without bias at
ρ = 0.5 (and the full ρ grid for the best method). At ρ = 1 the bias is log 1 = 0, and the
output must be bit-identical to vanilla (test).

### 5.4 Checks A–C (Phase 0)

- **A. Navigation mode.** The audit prompt is command mode (`route_as=command`, M5 C.11), the
  checkpoint was trained with `target_point_command`, and M4's prompt string equals the agent's
  command-mode string (`agent_simlingo.py` L488-528) for every command 1–6, with and without a
  differing next command. Record that the agent's stateful "last junction command" substitution
  (command 4 after a 1–3) cannot occur offline.
- **B. user_flag.** `user_flag` is None and `custom_prompt` is None: no `<SAFETY>` /
  `<INSTRUCTION_FOLLOWING>` prefix in any M4 prompt (the checkpoint was trained with
  `use_safety_flag: true`, so a stray prefix would change behaviour).
- **C. hist_len = 1.** Read from the checkpoint's `.hydra/config.yaml`; also assert no past
  trajectory enters `DrivingInput`. Consequence recorded for the paper: the only "ego history"
  SimLingo has is the speed text.

Output: a pass/fail table (`scripts/m4_checks.py`), exit code 1 on any fail. A and C are
static (CPU); B is static plus one prompt assertion inside the adapter.

### 5.5 Command audit (offline, ~500 junction frames)

**Frames.** From M6's `frame_index.csv`: frames whose command is 1, 2 or 3 (junction). The index
has no distance column; distance to the junction is `d = |target_point|`, the same quantity
SimLingo itself writes into the command prompt (`agent_simlingo.py` L490-491). Stratify over
bins 0–5, 5–10, 10–15, 15–20 m and command, seed 42, up to ~500 frames, saved as a pinned CSV so
every method and seed uses the same list. Frames beyond 20 m are excluded: SimLingo's path is
20 points at 1 m spacing, so beyond 20 m the turn is outside the predicted horizon and lateral
separation is meaningless. The sampler prints the available count per (command, bin) and takes
everything when a cell is short; if the total is < 300, the fix is extracting more shards
(a data task with M6), not changing the metric. The 1,000-frame M5 sample is 88 % follow-the-road,
so the junction set must come from the full ~17.5 K-frame index, not that sample.
Follow-the-road frames (command 4) are excluded from CSI but kept in CIS with M5's `by_command`
split.

**Per frame × method × ρ × seed:** generate (regen) under the true command and under each of the
other two junction commands; also teacher-force with the true command's commentary (held).

**Metrics.**
- **Offline drift:** ADE/FDE of q_p and q_w vs. unpruned vanilla SimLingo on the same frame.
- **CSI (command sensitivity index), my proposal:** for each swap c → c′, lateral separation of
  path endpoints |y_end(c) − y_end(c′)| divided by the oracle separation of the two exits at that
  frame's junction distance d (§5.6); CSI = median over frames and swaps, clipped to [0, 1.5].
  1 = the model separates its paths as much as the geometry allows, 0 = ignores the command.
  Only frames with d ≤ 15 m count (oracle separation ≥ 1 m; avoids dividing by ~0). CSI measures
  sensitivity, not correctness: offline there is no map, so a swap to an exit the junction may
  not have is still scored. The paper states this; the per-swap breakdown (L↔R, L↔S, R↔S) is
  logged so a reader can see it.
- **Command adherence rate:** share of (frame, command) where the path endpoint lands on the
  commanded side, reported per distance bin. Sign convention verified on data, not copied
  (step0_recon §3: ego x forward, y right; a command-1 left frame has tp_y = −11.22). Left
  y_end < −0.5 m, right > +0.5 m, straight |y_end| ≤ 0.5 m. Offline D50 = the distance where
  adherence crosses 50 % (linear interpolation between bin centres; "not reached" if it never does).
  Offline adherence falls with distance (the turn leaves the 20 m path horizon), the opposite of
  closed-loop success, so the offline D50 and gap are a descriptive proxy only; the paper's
  commitment gap D50 − D_feas uses M1's closed-loop junction suite (Phase 2).
- **CIS:** M5's `command_influence_share` (+ bootstrap CI), not a new formula. Computed by running
  M5's phase-1 frame runner with `ops=CAM_BLANK,ES_SWAP_SPEED,CMD_SWAP` on M4's adapters (they
  satisfy `AuditModel`), not by re-implementing interventions. The M4 grid registers its adapters
  in M5's model factory (one small, additive change to `run_grid.py`; Nour clears it with M5 before it merges).
- **Attention mass:** in the action-query forward, the share of attention from the 30 action
  queries onto command-text key positions vs. image key positions, averaged over heads, reported
  per layer and as the mean of the last 8 layers. Needs eager attention for that one forward.

### 5.6 Kinematic feasibility oracle D_feas

The shortest distance before a junction at which a command switch is still physically feasible:
`D_feas(v) = v·t_r + max(0, v² − v_turn²) / (2·a_max)`, with t_r, a_max from
`policy.corridor` (reaction 1.5 s, 6 m/s²) and v_turn = 5 m/s (new key
`calibration.oracle.v_turn_mps`). D_feas is computed **per frame at that frame's speed**;
the commitment gap is reported per speed bin (0–5, 5–10, >10 m/s) as D50(bin) − median D_feas(bin),
so speed is never averaged away.

Oracle exit lateral offset for CSI, along SimLingo's 20 m path (arc length): drive straight for d,
then turn on a circle of radius R = `calibration.oracle.turn_radius_m` = 10 m for the remaining
s = 20 − d metres, capped at a quarter turn (s ≤ πR/2 ≈ 15.7 m, after which the path is straight
in the new direction). Lateral offset y(s) = R(1 − cos(s/R)) for s ≤ πR/2, else R + (s − πR/2).
Left = −y, right = +y, straight = 0; oracle separation of c, c′ = |y_c − y_c′|. Pure functions,
unit-tested against hand calculations (e.g. d = 10 → s = 10 → y = 4.60 m).

### 5.7 Cost model

Analytic, per method and ρ: LLM prefill TFLOPs ≈ 2·N_params_LLM·L + attention term 4·L²·d·layers;
KV-cache MB = 2·layers(24)·kv_heads(2)·head_dim(64)·L·bytes. ViT TFLOPs constant for all
post-ViT methods (stated in the table). Measured ms/frame comes from M6's CUDA profiler when
available, otherwise wall-clock with `torch.cuda.synchronize`, flagged.

### 5.8 Runner and logging

`python -m drivesplit.calibration.run_m4` with config keys under `calibration.audit`
(methods, rhos, seeds, frames CSV, flush_every).

**Seeds and budget.** APT, LoFi, ToMe and Log-Bias are deterministic given the frame, so they run
once (seed 42); seeds 42/43/44 apply only to stochastic methods (random-split, and DriveSPLIT if
M3's policy samples). Per frame and setting: 3 generations (true + 2 swapped commands) + 1
teacher-forced pass for the audit, plus the CIS ops. Before any full run, a 20-frame smoke run
times ms/frame on the 3060; the full grid is then sized to fit overnight (≤ 10 h), cutting in
this order: ρ = 0.35 for non-headline methods, then frames per bin. The cut is logged. Resumable like M5's runners (same run_id skips
saved frames, refuses if settings or git commit changed). Per-frame rows to
`results/<run_id>/frames.parquet`; one summary row per method × ρ × seed to
`results/experiment_log.csv` via M6's `log_experiment_run`.

## 6. Phasing

- **Phase 0:** Checks A–C; reduction functions + adapters with CPU tests; cost model; junction
  sampler. (Plan's Phase 0 asks for Checks A–C + APT/LoFi stubs.)
- **Phase 1:** command audit runner, CSI/adherence/attention mass, Log-Bias, full offline table.
- **Phase 2:** D50 − D_feas with M1's junction suite; final matched-budget table incl. DriveSPLIT.

## 7. Decided, and left to the builder

**Decided by Nour:** approach A (post-ViT adapters on real SimLingo).

**My calls (Nour can overrule):** reuse M5's CIS; CSI and D_feas formulas above; ToMe single-shot
post-ViT; APT on 2 × 2 blocks to mirror random-split; distance bins; Log-Bias via 4-D additive
mask; fix M6's `fcntl` import with M5's `winlock` stand-in as a separate small commit and tell M6.

**Left to the builder:** internal function signatures, test fixtures, report figure styling,
parquet column order beyond the fields listed.

**Open with the team (not blocking M4 code):** the PDF's interface says `command`, the code says
`target_points`; raise at check-in.
