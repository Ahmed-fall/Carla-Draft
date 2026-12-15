# HANDOFF — DriveSPLIT Member 5: Causal Interventions & Shortcut Audit

> Paste this file into the repo root (or `docs/`) and tell Claude Code:
> **"Read HANDOFF_M5_CAUSAL_AUDIT.md fully. Do Step 0 (review) first and report back before writing code. Then implement Phase 0 with TDD."**

Owner: Yassin Mahmoud Alam Elden (Member 5)
Project: DriveSPLIT — Adaptive Pre-ViT Tokenization and Visual Grounding for Driving VLAs (target: IEEE ITSC / IV, 8-page IEEEtran)
Date of handoff: 2026-12-13

---

## 1. Your role, Claude Code

You are implementing the **causal audit harness** for a 6-person research project. You are a senior ML engineer. You:

1. **Review first, then build.** Before writing code, verify the facts in Section 3 against the actual SimLingo source, and report any mismatch.
2. Use **test-driven development**: every intervention and metric gets a unit test before its implementation.
3. Never silently change a definition in Section 5. If a definition is impossible as written, stop and explain why.
4. Keep everything reproducible: pinned commit, seeds 42/43/44, config-driven runs, one CSV row per run.
5. Do **not** download the full SimLingo dataset (≈1 TB+). Use the 2–3 shards Member 6 indexes, or the small local sample.

## 2. Project context (short)

DriveSPLIT replaces SimLingo's fixed patch grid with a learned coarse-to-fine patch splitter (SPLIT, arXiv 2611.05742) that runs **before** the ViT, conditioned on a runtime token budget ρ ∈ [0.35, 0.85] and the ego's driving corridor. A zero-parameter **Patch-Area Log-Bias** (+log k on attention logits for coarse visual tokens) restores visual attention mass in the LLM.

**Member 5's question:** when visual tokens are compressed, does SimLingo stay visually grounded and does its trajectory still follow its own reasoning — or does it fall back on ego-state shortcuts (e.g. "keep current speed")?

Other members (you consume their outputs, do not reimplement them):

| Member | Provides | Interface to you |
|---|---|---|
| M1 | CARLA 0.9.15 + Bench2Drive, latency-injected agent | Closed-loop logs; object-removal frames (Phase 2) |
| M2 | Multi-scale patchifier + SPLIT decision net | Model behind shared interface |
| M3 | PPO dynamic-budget policy | Same |
| M4 | Log-Bias + baselines (APT, LoFi/SVD-Prune, ToMe) | Same |
| M6 | Shared DataLoader, CUDA profiler, `experiment_log.csv`, bootstrap CIs | You import their DataLoader and write to their CSV |

Shared interface from the team plan:
```python
forward(images, ego_state, target_points, rho) -> (tokens, area_k, aux_timing)
```
**Member 5 needs an extension** (agreed or to be agreed with the lead): optional input `split_mask=None` and the mask returned in `aux`. Build against a stub if it does not exist yet.

## 2b. Local data already available (use this until M6's DataLoader exists)

Location: `D:\workstation\Carla Research\datasets\` (12 `.tar.gz`, ~12.3 GB, **still compressed**). Read `simlingo_index/DATASET_NOTES.md` there first.

| Scenario | Frames with camera + measurements + commentary |
|---|---|
| OppositeVehicleRunningRedLight (chunk 001) | 7,514 |
| SignalizedJunctionLeftTurn (chunk 001) | 8,205 |
| VehicleTurningRoute (data chunk 002; commentary chunk 001, 23/26 routes overlap) | 1,819 |
| **Total** | **17,538 frames, 426 routes** |

- `simlingo_index/frame_index.csv`: one row per frame (speed, target points, command, hazard flags, decision_lon/lat, template, commentary, rgb_path).
- `simlingo_index/phase0_sample_1000.csv`: stratified 1,000-frame sample (seed 42, ≤6 frames/route) → **use this for the Phase 0 injection check.**
- Archive layout: `data/simlingo/lb1_split/routes_training/<Scenario>/<Route>/{rgb,rgb_augmented,measurements,boxes,lidar}/NNNN.*`; labels under `commentary/…/commentary/`, `dreamer/…/dreamer/`, `drivelm/…/vqa/`.
- Use **`rgb/` only**; `rgb_augmented/` is a shifted/rotated camera (`augmentation_translation/rotation` in measurements).
- Extract only `rgb/` + `measurements/` (+ the label folders) for routes in the sample; skip lidar/boxes/rgb_augmented. Do not modify or delete the archives.
- Known gaps: no pedestrians (walker_hazard never set), no lateral decisions, 55% of frames are already stopped (stop-while-stopped = 8,349 frames: down-sample). Lateral follow-through is therefore Phase 2 (CARLA).
- Dreamer files give alternative futures per frame (`stop`, `slower`, `faster`, `crash`, `target_speed` waypoints): use them as reference trajectories when checking NEGATE/SWAP follow-through.

## 3. Facts about SimLingo you must verify in Step 0

Sources: SimLingo paper arXiv 2503.09594; repo https://github.com/RenzKa/simlingo ; `team_code/agent_simlingo.py`; checkpoints at huggingface.co/RenzKa/simlingo.

| # | Claimed fact | Where to verify |
|---|---|---|
| F1 | Camera: front RGB → JPEG encode/decode → BGR→RGB → bottom crop `rgb[:int(H - (H*4.8)//16)]` → `build_transform(448)` + `dynamic_preprocess(image_size=448, max_num=2)` → 2 tiles of 448×448 (+ optional thumbnail via `use_global_img`) | `team_code/agent_simlingo.py::tick` |
| F2 | ViT = InternViT-300M, patch 14 → 1,024 patches/tile, 2,048 total. Pixel-unshuffle 2×2 → 256 tokens/tile → **512 LLM visual tokens** into Qwen2-0.5B | model code under `simlingo_training/` |
| F3 | Ego state = prompt text `"Current speed: {speed} m/s."` (speed rounded to 0.1) + `"Target waypoint: <TARGET_POINT><TARGET_POINT>."` filled by an MLP. **No past ego trajectory is input.** | agent + model `placeholder_values` |
| F4 | With `use_cot`, prompt ends `"What should the ego do next?"`; commentary is generated, then waypoints are predicted conditioned on it via learnable action queries | model forward / generate |
| F5 | Outputs: `pred_speed_wps, pred_route, language = self.model(model_input)`. Path waypoints 1 per metre; speed waypoints every 0.25 s. Find exact counts N_p, N_w | model + config |
| F6 | Chat template `internlm2-chat`; assistant turn prefilled with `"Waypoints:"` in non-CoT mode | agent |
| F7 | Model built in **bf16**, TF32 enabled, `cudnn.benchmark = True` | agent globals |
| F8 | Dataset commentary records have `commentary`, `commentary_template`, `cause_object`, `cause_object_string`, `scenario_name`, `placeholder`; augmented templates live in `data/` | dataset_generation/, data/ |
| F9 | `eval_route_as` ∈ {`target_point`, `target_point_command`, `command`}. Use **`target_point`** for the whole audit unless the lead says otherwise | agent config |

**Step 0 deliverable:** a short `docs/step0_recon.md` that confirms or corrects F1–F9, names the exact file/function where commentary generation ends and action queries are appended, and the values of N_p and N_w.

## 4. Repository layout to create

```
causal_audit/
  __init__.py
  config/
    audit_default.yaml
  adapters/
    base.py                 # AuditModel protocol
    simlingo_adapter.py     # vanilla SimLingo
    drivesplit_adapter.py   # wraps M2/M3/M4 models via shared interface (+rho, split_mask)
    random_split_stub.py    # random mask at matched rho; baseline + unblocks work
  interventions/
    text.py                 # SELF, PARAPHRASE, NEGATE, SWAP, DELETE
    vision.py               # CAM_BLANK, NOISE, FOG, DARK; OBJ_REMOVE loader
    ego.py                  # ES_SWAP_SPEED, ES_SWAP_TP
  labels/
    decisions.py            # rule-based (longitudinal, lateral) labels from commentary/template
  donors.py                 # seeded donor matching
  determinism.py            # deterministic_fp32() context manager
  metrics.py                # ade/fde, rho_op, shortcut_ratio, mediation_share, follow_through
  run_audit.py              # CLI: python -m causal_audit.run_audit --config ...
  io.py                     # per-frame parquet + summary rows to experiment_log.csv
tests/
  test_determinism.py
  test_text_interventions.py
  test_vision_interventions.py
  test_ego_interventions.py
  test_metrics.py
  test_injection_check.py   # integration, marked @pytest.mark.gpu
docs/
  step0_recon.md
  metrics.md
```

### AuditModel protocol (adapters/base.py)

```python
class AuditModel(Protocol):
    name: str
    def prepare(self, sample) -> "Prepared": ...
        # Applies EXACT SimLingo preprocessing (F1). Returns tiles tensor, speed, target points, prompt.
    def generate(self, prep, *, rho=None, split_mask=None) -> "Rollout": ...
        # Greedy decode commentary, then action queries. Returns text, q_p, q_w, split_mask, n_tokens_vit, n_tokens_llm.
    def teacher_force(self, prep, commentary: str, *, rho=None, split_mask=None) -> "Rollout": ...
        # Puts `commentary` in the assistant turn exactly where generated text would be, appends action
        # queries, single forward pass, returns q_p, q_w. No sampling anywhere.
```

Key rule: **intervened inputs are applied to `Prepared`, after preprocessing**, so every intervention passes through the identical pipeline.

## 5. Frozen definitions (do not change without the lead)

Notation: a = (q_p, q_w). D = ADE or FDE in metres, computed **separately** for q_p and q_w. a_self = `teacher_force(own generated commentary)`.

### 5.1 Interventions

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

### 5.2 Metrics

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

### 5.3 Logged fields (one row per frame × model × rho × intervention × condition × mask_mode × seed)

`run_id, git_commit, seed, model, rho_target, rho_vit_realized, rho_llm_realized, n_tokens_vit, n_tokens_llm, intervention, condition, mask_mode, commentary_mode, ade_p, fde_p, ade_w, fde_w, decision_label, follow_through, frame_id, scenario_name, ms_per_frame`

Summary rows (aggregates) go to M6's `experiment_log.csv`; per-frame rows go to `results/<run_id>/frames.parquet`.

## 6. Determinism (critical)

SimLingo runs bf16 + TF32 + cudnn.benchmark (F7). 1e-3 m will fail for numerical reasons. Implement:

```python
@contextmanager
def deterministic_fp32(seed: int):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    ...  # model.float(); disable flash-attn -> eager/SDPA math path if needed
```

- The audit runs in **fp32** (0.5B LLM + 300M ViT fits easily in 24 GB). Latency numbers in the paper come from M6's bf16 profiler, never from audit runs.
- If injection still fails: compare **generate-with-KV-cache** path vs **single full-prefill** path. Define a_orig and a_reinject from the same path (full prefill of prompt + commentary + action queries). Document the residual in `docs/step0_recon.md`.

## 7. Work plan for you

### Step 0 — Review (no code yet)
1. Clone SimLingo at a pinned commit; read model + agent code; fill `docs/step0_recon.md` (F1–F9).
2. Review this handoff for errors and report: anything wrong, anything missing, anything risky.
3. Stop and report to Yassin.

### Phase 0 — Harness on vanilla SimLingo
1. `determinism.py` + test (two identical forwards → bitwise equal outputs on CPU; tolerance test on GPU).
2. `SimLingoAdapter.prepare/generate/teacher_force` + tests on 5 frames from the local sample.
3. `metrics.py` (ADE/FDE first) + tests with hand-computed toy trajectories.
4. `test_injection_check.py`: run SELF on 1,000 frames (or all local frames if fewer); report pass rate for q_p and q_w.
5. `docs/metrics.md` = Section 5 verbatim + any corrections agreed.

**Phase 0 done when:** injection pass ≥ 99%, all unit tests green, one summary row in `experiment_log.csv`.

### Phase 1 — Full offline audit
1. `labels/decisions.py` from `commentary_template` (+ keyword fallback); test on 50 hand-labelled commentaries.
2. Text interventions + tests (each output string checked; NEGATE/SWAP change the label; PARAPHRASE keeps it).
3. Vision + ego interventions + tests (shapes, value ranges, applied post-preprocessing).
4. `random_split_stub.py` at matched ρ; then `drivesplit_adapter.py` once M2/M4 deliver.
5. `run_audit.py` grid: models {vanilla, random-split, uncalibrated SPLIT, SPLIT+LogBias, APT, ToMe} × ρ {0.7, 0.5, 0.35} × conditions {clean, noise30, noise50, fog0.3, fog0.7, dark} × mask_mode × seeds {42, 43, 44}. Make the grid configurable; start with 200 frames.
6. Plot: log2(SR) vs ρ per model, with CIs; ρ_op bars per text intervention; follow-through vs ρ.

**Phase 1 done when:** audit table for ρ ∈ {0.7, 0.5, 0.35} with CIs exists and is reproducible from one command.

### Phase 2 — Closed loop & counterfactual frames (with M1)
- OBJ_REMOVE loader for M1's paired frames (sync mode: freeze world, move hazard actor away, re-render same tick).
- Audit on CARLA rain presets; follow-through on closed-loop logs.
- Optional: CARLA-GS-style LLM corner cases (cut-in, sudden brake, lane drift) as stress frames, filtered by TTC < 1 s.

## 8. Things you must NOT do

- Don't change SimLingo's preprocessing or prompt wording except through a declared intervention.
- Don't use sampling anywhere in the audit; greedy only.
- Don't compute any metric against expert ground truth and call it "drift" — drift is vs a_self (expert-GT ADE may be logged as an extra column).
- Don't report a ratio from a denominator under 0.05 m.
- Don't push to the shared repo's main branch; work on `m5/causal-audit` and open PRs.

## 9. Open questions (ask Yassin, who will ask the lead)

1. Shared interface: will it accept/return `split_mask`?
2. ρ definition: ViT space (vs 2,048) or LLM space (vs 512)? We log both regardless.
3. Approval to run the audit in fp32.
4. Target-point vs command navigation for the project.
5. Exact paths of M6's DataLoader and `experiment_log.csv`.

## 10. Reference papers (put PDFs in `docs/papers/`)

- SPLIT — Learning Hierarchical Patch Splitting Policies for Faster ViTs, arXiv 2611.05742 (the method DriveSPLIT builds on)
- SimLingo — arXiv 2503.09594 (base model)
- Measuring the Reasoning–Action Coupling in Driving VLAs through Counterfactuals — arXiv 2610.30953 (source of PARAPHRASE/NEGATE/SWAP/DELETE and the re-injection check)
- Lost in Fog — arXiv 2605.21446 (corruption protocol)
- BLUE — arXiv 2606.08684 (optional CoT gate; checkpoint `George-Ling/blue_gate`)
- Clutch — arXiv 2612.06901 (CoT–trajectory following in driving VLAs)
- CARLA-GS — arXiv 2607.07601 (corner-case synthesis; source of the object-edit counterfactual idea)
