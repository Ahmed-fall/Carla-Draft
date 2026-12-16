# DriveSPLIT: Locked Decisions

Status: **LOCKED** (approved by M1 / integration lead, 2026-12-16). Changes need a new entry in §12.

Scope: every open architectural, research and integration issue from the 16 Dec review. Each
decision names the option chosen, the option rejected and why, the owner, and the files.

Citation prefixes (all line numbers checked against the code):

| Prefix | Source |
|---|---|
| `sl:` | SimLingo `RenzKa/simlingo@743b243afd6cf5ff51b9fa1f8cac86f22d569684` (`third_party/simlingo`) |
| `hf:` | `OpenGVLab/InternVL2-1B@0d75ccd166b1d0b79446ae6c5d1a4a667f1e6187` remote code |
| `main:` `m1:` `m2:` `m3:` `m4:` | `origin/main` (d6ad625), `m1/carla-latency` (d0867f2), `origin/m2-patchifier` (c47b8d9), `origin/m3/ppo-corridor` (f485259), `origin/m4/logbias-baselines` (034f4e2) |

Hardware target: one Ubuntu 22.04 workstation, RTX 4070 Ti (12 GB), CARLA 0.9.15 + Bench2Drive.

---

## 0. Process rules

1. `main` is **not** branch-protected. PRs are merged first and their faults are fixed in follow-up
   PRs; this document is the list of those fixes.
2. Every number in the paper comes from code on `main` at a logged `git_commit`
   (`results/experiment_log.csv`).
3. `third_party/` is never edited. SimLingo behaviour is changed only by wrapping objects the agent
   already exposes.

---

## 1. Summary

| ID | Topic | Decision | Owner |
|---|---|---|---|
| D1 | Pre-ViT speedup path | Kept 56 px region = 16 vanilla 14 px ViT patches → 4 LLM tokens; merged region = 4 coarse patches (2×2-avg-pooled image + original 14 px conv) → 1 LLM token; both through the **unchanged** pixel shuffle + `mlp1`. ρ = 1 ≡ vanilla bit for bit. Delivered as a backend for M4's `DriveSplitAdapter` (`select_mask` + `encode`); masks are `merged_mask`, tile-major, **True = merged**, everywhere. | M2, M3 |
| D1b | Coarse-token fidelity | Training-free first; gate = offline waypoint L2 at ρ = 0.7 within 5 % of vanilla. On failure only: distil the coarse conv. | M2 |
| D2 | CARLA compression hook | `CompressedDrivingModel` proxy replaces `agent.model` for **every** method (vanilla included); six hard guards. | M1 |
| D3 | Interface contract | `forward(images, ego_state, nav: NavInput, rho)`; LLM-space tokens `[B, n_llm, 896]`, `area_k ∈ {1, 4}`, M5 token order. | M1 (draft), M2/M3/M4 |
| D3b | Distance string | Kept exactly as SimLingo writes it; fallback `default_junction_m = 20`; "distance dropped" ablation. Paper says "map-free", not "vision-only". | M3 |
| D4 | Latency wrapper | `blocking` primary, `d = ceil(T / 50 ms)`; `fifo` ablation only; held ticks run the agent's non-model bookkeeping. | M1 |
| D5a | Budget controller | M3 PI duals (equality, η = 1, c = 10, clip 0.2). | M3 |
| D5b | APT | M4's `block_entropy` / `apt_reduce` is canonical; M3's copy deleted (fixes a crash on real data). | M3 |
| D5c | Budget rounding | M5's `merge_count` moved to `drivesplit/budget.py`; single source. | M5 |
| D5d | `n_tokens_vit` | Logs the tokens the ViT actually processed. | M5, M4 |
| D6a | Naming | `ES_SWAP_SPEED` / `ES_SWAP_TP` kept in code; paper: SPEED-swap / TP-swap, SR_speed. Legacy "ego-history" stub deleted. | M5, M1 |
| D6b | `frame_index_v2.csv` | Language and kinematic labels in separate columns; `decision_lon` removed; tracked in git with a SHA-256. | M6 |
| D7 | M6 deliverables | M6 keeps every item the plan gives him: 10K loader + index v2, CUDA stage profiler, shared bootstrap CIs and plots. M4 own runner; M2 D1; M1 CARLA + integration. | M6 (+ all) |
| D8 | 12 GB VRAM | bf16 everywhere except the fp32 injection gate; no flash-attn; SimLingo memory fraction 0.38 alongside CARLA; peak ≤ 11.0 GiB gate. | M1, M2, M3 |
| D9 | Git integration | Merge #3 → #2 → M2 PR; reset local `main`; rebuild M1 as `m1/integration` from M1-owned paths; hygiene PR; follow-ups. | M1 |

---

## 2. D1: Pre-ViT speedup path (M2 + M3)

### 2.1 Why the current M2 path is replaced

- M2's mixed projection always outputs the full grid, 256 LLM tokens per tile
  (`m2:drivesplit/vision/sparse_encoder.py:319`); a 28 px ViT token fills one LLM slot by
  copying itself 4× (`:453-463`), and 56 px tokens are rejected when the adapter is on (`:467`).
  It compresses ViT tokens only; the LLM sequence never shrinks.
- In M2's selection ρ = 1 means "all 28 px" (`m2:drivesplit/vision/selection.py:5,15`) and ρ > 1
  refines to 14 px (`:17`), so vanilla SimLingo is not a point on M2's curve.
- M3/M4/M5 measure ρ in LLM tokens / 512 (M5 decision C.6) and M3's action is keep-4 vs merge-to-1
  LLM tokens per 56 px region. M2 must produce exactly that.

### 2.2 Facts the design relies on

| Fact | Citation |
|---|---|
| Patch embed `Conv2d(3,1024,14,14)`; learned absolute positions; CLS | `hf:modeling_intern_vit.py:141-152` |
| `_get_pos_embed` bicubic resample (identity at 32×32) | `hf:modeling_intern_vit.py:154-160` |
| `InternVisionModel.forward(pixel_embeds=...)` bypasses the embedder | `hf:modeling_intern_vit.py:398-412` |
| No positional term in attention, no final norm; `select_layer = -1` | `hf:modeling_intern_vit.py:267-293`, `hf:config.json:101` |
| Pixel shuffle v2 is reshape/permute only; channels of LLM token (i, j) = [(2i,2j), (2i,2j+1), (2i+1,2j), (2i+1,2j+1)] | `hf:modeling_internvl_chat.py:168-182` |
| `mlp1` = LN(4096) → Linear(4096, 896) → GELU → Linear(896, 896), per token | `hf:modeling_internvl_chat.py:78-83` |
| `extract_feature` = ViT → drop CLS → square reshape → pixel shuffle → `mlp1` | `hf:modeling_internvl_chat.py:184-202` |
| SimLingo has no KV cache: every decode step re-runs the full sequence | `sl:simlingo_training/models/language_model/llm.py:217-234` |
| M5's LLM token order: raster per tile, merged 2×2 block emitted once at its top-left | `main:drivesplit/causal/adapters/random_split.py:46-66` |

### 2.3 Mask convention, backend contract and specification

**Mask convention (every interface, every member).** A split decision is a `merged_mask`: 1-D
bool, tile-major, shape `[n_tiles · 8 · 8] = [128]`, one entry per 56 px region (= one 2×2 block of
LLM tokens), **True = merged**. This is already the convention of M5's `split_mask`
(`main:drivesplit/causal/adapters/random_split.py:46-66`), M3's `m5_split_mask`
(`canvas_to_tile_major(~keep)`, `m3:drivesplit/policy/drivesplit_model.py`) and M4's
`DriveSplitAdapter._check_mask` (`main:drivesplit/calibration/adapters.py:175`). A keep mask exists
only inside a function and is always derived there as `keep = ~merged_mask`; it never crosses an
interface.

**Backend contract (M4, adopted 2026-12-16).** DriveSPLIT reaches SimLingo through M4's
`DriveSplitAdapter` (`main:drivesplit/calibration/adapters.py:152-231`; contract text in
`main:docs/m4/phase2_contracts.md`). No second adapter is written.

| Piece | Contract | Owner |
|---|---|---|
| Factory | `calibration.final.split_backend_factory: "drivesplit.vision.previt_backend:build_backend"`, called as `build_backend(base=, cfg=, checkpoint_path=)` with `vision.checkpoint_path` (`adapters.py:237-253`) | M2 + M3 |
| `select_mask(tiles, *, speed, target_points, command, rho, frame_id, seed, salt)` | returns `np.ndarray[bool]` `(128,)` merged_mask with exactly `merge_count(512, 128, rho)` True entries (D5c); `command=None` means route-only SPLIT; deterministic given `(frame_id, seed, salt)` | M3 (policy, `exact` mode) |
| `encode(tiles, merged_mask)` | returns `SplitEncoding(tokens [n_llm, 896] in M5 LLM order, area_k [n_llm] ∈ {1, 4} summing to 512, n_tokens_vit)`; this is `encode_previt` below | M2 |
| Checks already in M4's adapter | mask dtype/shape/count (`adapters.py:175-184`), token shape, area values and sum, `n_tokens_vit > 0` (`:198-213`); the runner checks the backend at ρ = 1 against dense SimLingo before any compressed cell (`main:drivesplit/calibration/run_m4.py:82`) | M4 |

### 2.4 `encode_previt` (`drivesplit/vision/sparse_encoder.py`)

Inputs: `x` normalised tiles `[2, 3, 448, 448]`; `merged_mask` `[128]` bool (convention above).

**Synchronisation rule (G5 timing integrity):** exactly **one** device→host copy per frame
(`merged_cpu = torch.as_tensor(merged_mask).cpu()`, charged to `T_policy`; free when the mask
already comes from NumPy). All index tensors are built from `merged_cpu` with vectorised CPU ops,
staged in pinned memory and moved once with `non_blocking=True`. No `.item()`, `nonzero()` or
boolean-mask indexing on CUDA tensors anywhere in the path, and no Python loop over mask elements.

```python
merged = merged_cpu.reshape(2, 8, 8)                              # True = merged (convention)

# --- shortcut: rho = 1 (nothing merged) is vanilla, bit for bit --------------------------
if not bool(merged.any()):
    return SplitEncoding(model.extract_feature(x).reshape(512, 896),
                         torch.ones(512, dtype=torch.long), n_tokens_vit=2 * 1025)

keep = ~merged                                                    # derived here, never passed in
# --- indices (CPU, vectorised) ---------------------------------------------------------
Kf = keep.repeat_interleave(4, 1).repeat_interleave(4, 2)         # [2,32,32] fine patches kept
Kc = merged.repeat_interleave(2, 1).repeat_interleave(2, 2)       # [2,16,16] coarse patches used
fine_idx   = [Kf[t].flatten().nonzero().squeeze(1) for t in (0, 1)]   # CPU tensors, raster order
coarse_idx = [Kc[t].flatten().nonzero().squeeze(1) for t in (0, 1)]
Mf = keep.repeat_interleave(2, 1).repeat_interleave(2, 2)         # [2,16,16] fine LLM positions
A  = torch.zeros(2, 16, 16, dtype=torch.bool); A[:, ::2, ::2] = merged   # coarse anchors
emit_idx = (Mf | A).flatten().nonzero().squeeze(1)                 # LLM order (= M5 order)
# ... all moved to GPU in one pinned, non_blocking transfer

# --- embeddings ------------------------------------------------------------------------
E_f   = vm.embeddings(x)                                           # [2,1025,1024] CLS+pos (vanilla)
pos_f = vm.embeddings._get_pos_embed(vm.embeddings.position_embedding[:, 1:], 32, 32)  # [1,1024,1024]
pos_c = F.avg_pool2d(pos_f.transpose(1, 2).reshape(1, 1024, 32, 32), 2).flatten(2).transpose(1, 2)
E_c   = vm.embeddings.patch_embedding(F.avg_pool2d(x, 2)).flatten(2).transpose(1, 2) + pos_c  # [2,256,1024]

# --- ViT per tile (no cross-tile attention, exactly as vanilla) -----------------------
G_f = x.new_zeros(2, 1024, 1024); G_c = x.new_zeros(2, 256, 1024)
for t in (0, 1):                                                   # two launches; see G5 diagnostic
    S = torch.cat([E_f[t, :1], E_f[t, 1:].index_select(0, fine_idx[t]),
                   E_c[t].index_select(0, coarse_idx[t])])[None]  # [1, 257 + 12 k_t, 1024]
    H = vm(pixel_embeds=S).last_hidden_state[0, 1:]
    nf = fine_idx[t].numel()                                       # host int (CPU tensor)
    G_f[t].index_copy_(0, fine_idx[t], H[:nf]); G_c[t].index_copy_(0, coarse_idx[t], H[nf:])

# --- unchanged pixel shuffle + mlp1 --------------------------------------------------
PS_f = model.pixel_shuffle(G_f.view(2, 32, 32, 1024), 0.5)        # [2,16,16,4096]
PS_c = model.pixel_shuffle(G_c.view(2, 16, 16, 1024), 0.5)        # [2, 8, 8,4096]
up_c = PS_c.repeat_interleave(2, 1).repeat_interleave(2, 2)        # coarse value at its anchor
Zfull = torch.where(Mf_gpu[..., None], PS_f, up_c)                 # [2,16,16,4096]
Z = Zfull.reshape(-1, 4096).index_select(0, emit_idx_gpu)          # [n_llm, 4096]
V = model.mlp1(Z)                                                  # [n_llm, 896]
area_k = torch.where(Mf.flatten()[emit_idx], 1, 4)                 # LLM-token units
return SplitEncoding(V, area_k, n_tokens_vit=2 + sum(f.numel() + c.numel() for f, c in zip(fine_idx, coarse_idx)))
```

Mask-inversion guard (test, M2): for a mask with exactly one True entry at region r, the encoding has
511 − 3 = 509 tokens and `area_k == 4` only at r's anchor; for the all-False mask it equals
`extract_feature` exactly.

Coarse patch rationale: `avg_pool2d(x, 2)` followed by the original 14 px conv is exactly a 28 px
conv whose kernel is the 14 px kernel spread over 2×2 blocks / 4. It is a real downscaled image,
the content scale InternViT already sees on InternVL's thumbnail tile. M2's tiled kernel
(`m2:drivesplit/vision/multiscale_embeddings.py:23,168`) overlays four sub-patches instead and is
rejected. Coarse positions are the exact centroids in the fine frame (2×2 average of the fine grid).

### 2.5 Contracts and expected savings

- ρ = 1: guaranteed bit-identical by the shortcut. The general path at all-keep is the same
  math but calls the ViT at batch 1 per tile instead of batch 2; GEMM shapes can change rounding
  on GPU, so it is tested to max|Δ| ≤ 1e-5 in fp32, not for equality.
- Token counts (lattice of D5c): ρ = 0.70 / 0.50 / 0.35 → **359 / 257 / 179** LLM tokens and
  **1,438 / 1,030 / 718** ViT tokens (= 4·n_llm + 2 CLS) vs 2,050 vanilla. Linear ViT FLOPs scale
  to 0.701 / 0.502 / 0.350; attention saves more (quadratic per tile). The LLM saves on every
  decode step because SimLingo has no KV cache, including the full-vocabulary logits it computes
  for every position (`sl:simlingo_training/models/language_model/llm.py:133-141`).
- Real milliseconds are measured by G5; these are analytic expectations only.

### 2.6 Minimal edits

**M2**

- `multiscale_embeddings.py`: `coarse_mode="downsample"` (avg-pool + original conv) and
  avg-pooled coarse positions become the only DriveSPLIT path.
- `sparse_encoder.py`: add `encode_previt` (§2.4); reuse the per-sample `pixel_embeds` loop
  (`m2:drivesplit/vision/sparse_encoder.py:169-200`).
- `selection.py`: remove the ρ > 1 refine branch and the 56 px ViT level from the DriveSPLIT path;
  ρ is LLM tokens / 512.
- Delete `sparse_projection_adapter.py`, the Patch28-to-MLP1 adapter, `docs/m2_patch28_mlp1_adapter.md`,
  `scripts/{train_m2_patch28_adapter_kaggle,train_m2_patch28_adapter_post_mse,validate_m2_patch28_adapter_kaggle,validate_m2_sparse_projection_adapter_kaggle}.py`
  and their tests (`tests/test_m2_sparse_projection_adapter*.py`,
  `tests/test_m2_mixed_scale_patch28_adapter.py`, `tests/test_m2_patch28_mlp1_adapter_integration.py`).
- Warm-start target (plan item 4) per region r: `y_r = 1 - cos(mean of r's 4 fine LLM tokens, r's
  coarse LLM token)`, computed once on cached frames (128 floats per frame).
- New `drivesplit/vision/previt_backend.py::build_backend`: the factory of §2.3, returning an object
  whose `encode` is `encode_previt` and whose `select_mask` calls M3's policy. No new adapter: M4's
  `DriveSplitAdapter` does the prompt splice, budget checks and Log-Bias.

**M3**

- New region encoder `coarse28_mean` (mean of the region's 4 `E_c` tokens), replacing
  `m2_internvit` (`m3:drivesplit/policy/checkpoint.py:30,33-46`).
- `select_mask` for the backend: the policy in `exact` mode, returned as `merged_mask`
  (`canvas_to_tile_major(~keep)`), `command=None` → route-only prior.
- The final policy is trained and evaluated through `DriveSplitAdapter` with the pre-ViT backend
  (`m5_bridge`'s post-ViT emulation stays only as an ablation). The random-split control uses the
  same backend with random merged masks; M5's post-ViT averaging stays as one ablation row.

### 2.7 D1b: fidelity gate and fallback

Gate: offline waypoint L2 vs vanilla at ρ = 0.7 within 5 % (plan's M2 target), on the 10K loader.
If it fails, and only then: train the coarse conv alone (init = §2.4 kernel, 2.4 M parameters) to
match M5's post-ViT averaged token (mean of the region's 4 dense LLM tokens) with MSE in 896-d,
ViT/`mlp1`/LLM frozen, gradient checkpointing on, micro-batch 4 tiles (`scripts/m2_distill_coarse.py`).

---

## 3. D2: CARLA compression hook and anti-silent-failure guards (M1)

### 3.1 Bugs being fixed

| Bug | Evidence |
|---|---|
| Non-vanilla runs silently drive vanilla SimLingo: the module is attached with `setattr`, which nothing in SimLingo reads | `m1:drivesplit/carla/simlingo_agent_adapter.py:135-143` |
| SimLingo's own splice silently truncates when slot and token counts differ | `sl:simlingo_training/models/encoder/internvl2_model.py:123-130` |
| The agent hard-codes `num_image_token × 2` slots, so an odd token count cannot be expressed | `sl:team_code/agent_simlingo.py:600-605,636-638` |

### 3.2 Proxy (`drivesplit/carla/compressed_model.py`)

The agent calls `self.model(model_input)` and unpacks `(speed_wps, route, language)`
(`sl:team_code/agent_simlingo.py:683-684`, `sl:simlingo_training/models/driving.py:187`).

```python
class CompressedDrivingModel(torch.nn.Module):
    def __init__(self, base, adapter, *, method: str, rho: float):
        super().__init__()
        self.base = base                       # the agent's DrivingModel (weights shared, not copied)
        self.adapter = adapter                 # SimLingoAdapter family, dtype=bf16, max_new_tokens=100
        ...
    def __getattr__(self, name):               # everything the agent touches besides forward()
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base, name)
    def forward(self, di):
        prep = prepared_from_driving_input(di, n_llm=self.adapter.num_image_tokens, tokenizer=...)
        r = self.adapter.generate(prep)        # identical calls to DrivingModel.forward (M5)
        self._guards(prep, r)
        raw = r.extras["raw_preds"]            # M5: _action_from stores get_predictions() output
        return raw["speed_wps"], raw["route"], [r.text]
```

Installed in `DriveSPLITCarlaAgent.setup` right after `base_agent.setup(ckpt)`:
`base_agent.model = CompressedDrivingModel(base_agent.model, build_adapter(cfg, ...), ...)`. The
`setattr` lines are deleted. `max_new_tokens = 100` matches `sl:simlingo_training/models/driving.py:147`.

### 3.3 `prepared_from_driving_input`

The agent's `DrivingInput.prompt_inference` carries `phrase_ids`, `phrase_valid`, `phrase_mask`,
`placeholder_values` and `language_string` (`sl:team_code/agent_simlingo.py:642-664`).

1. Locate the `<IMG_CONTEXT>` run (on a CPU copy of the ids). Assert: exactly 512 ids, contiguous,
   preceded by `<img>` and followed by `</img>`.
2. Drop the **last** `512 - n_llm` of them from `phrase_ids`, `phrase_valid` **and** `phrase_mask`
   with the same index; `<img>` / `</img>` stay.
3. Rewrite the image run in `language_string` to `n_llm` copies (logging only).
4. Carry `placeholder_values`, `camera_images` (bf16, already JPEG-round-tripped by the agent,
   `sl:team_code/agent_simlingo.py:370-372`) and `target_point` unchanged.
5. Assert `phrase_valid == (phrase_ids != pad_token_id)` after the edit (the agent's rule, `:645-646`).
6. At `n_llm == 512` nothing is dropped: assert `torch.equal` on ids and both masks against the
   stock prompt (G7).

M5's `SimLingoAdapter._driving_input` takes the edited masks from `Prepared` when present
(small M5 edit) instead of rebuilding them.

### 3.4 Runtime guards (raise, never warn)

| Guard | Check |
|---|---|
| G1 | `<IMG_CONTEXT>` count in the prompt == spliced tokens == `n_llm(method, rho)` |
| G2 | ρ < 1 ⇒ `n_llm < 512`; full-tile vanilla `extract_feature` calls per step: 0 for pre-ViT methods, exactly 1 for post-ViT methods (counted by a wrapper) |
| G3 | `abs(realized_rho - target_rho) <= 1.5/512 + 1e-6` per step in `exact` mode (`0.5/512` for LoFi / ToMe) |
| G4 | `adapter.name == cfg.vision.method` and `adapter.dtype == torch.bfloat16` |
| G5 | `agent.user_flag is None and agent.custom_prompt is None` every step |
| G6 | At route start, vanilla through the proxy gives controls identical to the stock agent |

Per-step telemetry adds `n_tokens_llm`, `n_tokens_vit`, `realized_rho`.

### 3.5 `scripts/check_interface.py`

Today it runs ρ = 0.5 only and checks shapes (`main:scripts/check_interface.py:38-40`); `drivesplit`
passes while returning effective ρ = 1.000. New checks:

- ρ ∈ {0.7, 0.5, 0.35} with `policy.decision_mode=exact`;
- `abs(eff_rho - rho) <= 1.5/base + 1e-6`;
- `tokens.shape[-2] == round(eff_rho * base) < base`;
- output at ρ < 1 differs from output at ρ = 1; output at ρ = 1 equals vanilla;
- adapter section on the tiny CPU SimLingo (`main:tests/causal/simlingo_fakes.py`): G1 and
  ρ = 1 bit-equality for every registered adapter.

---

## 4. D3: Interface contract and prompt hygiene

```python
class NavInput(NamedTuple):
    command: torch.LongTensor        # [B] RoadOption 1..6 (agent far_command, sl:agent_simlingo.py:442,515)
    next_command: torch.LongTensor   # [B]
    target_points: torch.FloatTensor # [B, 2, 2] ego frame [tp, next_tp] (sl:agent_simlingo.py:463-465,473)
    dist_to_command_m: torch.LongTensor  # [B] int(|tp0|), identical to the prompt (sl:agent_simlingo.py:490-491)
    route_as: str                    # "target_point" (Bench2Drive) | "command" (junction suite, audits)

def forward(images, ego_state, nav: NavInput, rho: float) -> VisionOutput
# tokens [B, n_llm, 896] post-mlp1 in M5 order; area_k [B, n_llm] in {1, 4};
# aux: n_tokens_vit, n_tokens_llm, realized_rho, merged_mask (tile-major, True = merged), t_* timings
```

- Equal `n_llm` across a batch is required (`exact` mode); adapters run B = 1.
- Rejected: `command` only (Bench2Drive runs target-point prompts, `sl:team_code/config_simlingo.py:7`);
  `target_points` only (the command suite needs swapped commands, which target points cannot
  express without a map); M3's dtype sniffing (`m3:drivesplit/policy/drivesplit_model.py:52-62`),
  which is ambiguous.
- **Leakage statement (paper):** splitter inputs ⊆ {camera, ego speed, Leaderboard global plan
  (target points, RoadOption)}, the inputs every Bench2Drive agent receives. No HD map, lane graph
  or privileged actor state. The paper says "map-free", not "vision-only".
- **One prompt builder:** `main:drivesplit/causal/adapters/simlingo_adapter.py:93-129` (CoT on,
  `sl:team_code/config_simlingo.py:9`). Closed loop uses the agent's own prompt (§3.3).
- **Check B:** `user_flag` must be `None`. `user_flag == 1` injects `<INSTRUCTION_FOLLOWING>` and
  `True == 1` in Python (`sl:team_code/agent_simlingo.py:546-549`). The thread that could set it is
  commented out (`:109`). `m1:config.yaml:107` (`expected_user_flag: true`) and
  `m1:drivesplit/calibration/command_audit.py:38` are wrong and are deleted.

### 4.1 D3b: the distance string

- Training writes the same "in N meter" from the route target point
  (`sl:simlingo_training/dataloader/dataset_base.py:501-531`), so N is in-distribution; dropping it
  would change the LLM's input.
- N is the distance to the next route target point (route planner,
  `sl:team_code/agent_simlingo.py:439-449`), not the true junction distance. M3 uses it as a proxy.
- Fallback when absent or non-finite: `default_junction_m = 20`
  (`m3:drivesplit/policy/command_prior.py:64,200`); junctions beyond 60 m fall back to the plain
  corridor (`:202-203`).
- Ablation row at ρ = 0.5: prior with distance dropped.
- Paper sentence: "N is SimLingo's own distance to the next route target point, used by the
  splitter as a junction-distance proxy."

---

## 5. D4: Latency wrapper (M1)

### 5.1 Decision

- **Primary mode `blocking`.** One GPU cannot start an inference while one is running.
- **`d = ceil(T_infer / 50 ms)`**, replacing `floor` (`m1:drivesplit/carla/latency_wrapper.py:60-66`).
  A command computed from the observation at tick t is ready at wall time t·50 + T and can first be
  applied at tick t + ceil(T/50); `floor` applies it before it exists. Deviation from the plan text,
  recorded here.
- **`fifo` kept as an ablation only** (top-2 configs, Dev10): it isolates observation age from update
  rate. Never the default (`m1:drivesplit/carla/latency_wrapper.py:241` currently defaults to it).
- Held actuation = previous PID command (as the plan states), identical for all methods.
- In CARLA synchronous mode the server waits for the client's tick, so it is not rendering while
  the agent infers: `T_infer` is measured without render contention.

### 5.2 Blocking schedule (asserted by G6)

Tick 0: inference on frame 0, measured T₀, `d₀ = ceil(T₀/50)`. Ticks 1 … d₀−1: hold the previous
command. Tick d₀: apply frame 0's command **and** start inference on frame d₀. This matches the
current code path (`m1:drivesplit/carla/latency_wrapper.py:345-377`, `busy_until = tick + d`,
`ready_tick = tick + d`). With `ceil`, any T > 0 gives d ≥ 1.

### 5.3 Held-tick bookkeeping fix

Today held ticks skip `base_agent.run_step` entirely (`m1:drivesplit/carla/latency_wrapper.py:345-366`).
Stock SimLingo needs per-tick work that has nothing to do with the model:

| Per-tick state | Where | Effect of skipping |
|---|---|---|
| UKF predict/update with `self.control` | `sl:team_code/agent_simlingo.py:423-432` (comment at `:679`) | filter misses d updates |
| Route planner progress, target point, `last_command`, `commands` | `:439-458` | stale navigation |
| `self.step` (initial-brake window, metric index) | `:670,787` | initial delay stretched |
| Stuck detector | `:768-771` | counts model calls, not ticks |
| `metric_info[step]` + `metric_info.json` | `:792-798` (`get_metric_info` from the Leaderboard base agent) | **gaps corrupt Bench2Drive Comfortness/Efficiency** |

Held tick routine:

```python
a = self.base_agent
a.step += 1
a.tick(input_data)                      # UKF, route planner, commands, prompt (CPU only; not timed)
a.stuck_detector = a.stuck_detector + 1 if speed < 0.1 else 0
a.metric_info[a.step] = a.get_metric_info(); dump as the agent does (:794-798)
applied = held command; a.control = applied
```

After **every** tick (held or inference): `base_agent.control = applied`, so the next UKF predict
uses the actuation CARLA actually executed. `force_move` (creep) is applied only when a new control
is computed (inference ticks), as in stock code. `tick()` side effects were audited: besides the
state above it only overwrites `DrivingInput`, `prompt`, `prompt_tp`, `target_points` and appends to
the bounded `image_buffer` (`deque(maxlen=...)`, `:133,382`), which is harmless.

---

## 6. D5: Budget controller and shared-code deduplication

### 6.1 D5a: controller

Adopt M3's defaults: `dual_mode: equality`, `lagrangian_eta: 1.0`, `augmented_coef: 10.0`,
`ppo_clip_eps: 0.2` (`m3:config.yaml:71,86,89,90`).

| Setting | err 0.70 / 0.50 / 0.35 | Source |
|---|---|---|
| Plan as written (one-sided, η = 0.05) | 0.3526 / 0.1699 / 0.0300, FAIL | `m3:docs/m3/verification/dual_tuning.md:7` |
| Best one-sided (η = 1, c = 10) | 0.0152 / 0.0004 / 0.0013 | `:23` |
| **Adopted** (equality, η = 1, c = 10) | **0.0010 / 0.0010 / 0.0005** | `:19` |

- ρ is a two-sided target and the metric is two-sided, so equality duals are the right constraint.
- Budget error is reported in `expected` mode (the dynamic controller). **All** comparisons, audits
  and CARLA runs use `exact` mode (lattice error ≤ 1.5/512).
- Tuning used one seed; the adopted setting was verified on 3 seeds (synthetic). It is re-checked
  on SimLingo in the first real PPO run.

### 6.2 D5b: APT

- Canonical: M4 `block_entropy` / `apt_reduce` (`m4:drivesplit/calibration/reduction.py:41-98`): it
  works on the pixels the ViT sees, in tile-major order, and merges the lowest entropy first with
  stable ties.
- M3's `region_entropy` / `grey_from_rgb_uint8` (`m3:drivesplit/policy/baselines.py:53-71`) are
  deleted: different binning, opposite tie order, canvas order.
- **Bug fixed:** the `entropy` selector raises without entropy
  (`m3:drivesplit/policy/baselines.py:103-105`) and only `SyntheticHazardTask` computes it
  (`m3:drivesplit/policy/rewards.py:84-86`); `SimLingoDriftTask` (`:120`) does not, so M3's APT
  comparison would crash on real SimLingo. `SimLingoDriftTask` computes entropy with M4's
  `block_entropy` and converts tile-major → canvas order.

### 6.3 D5c: budget rounding

- Single function: M5 `merge_count` (`main:drivesplit/causal/adapters/random_split.py:35-43`),
  moved to pure-Python `drivesplit/budget.py` with `n_llm_tokens(rho)`, `realized_rho`, `RHO_TOL`.
  `random_split` re-exports it; M4 already uses it (`m4:drivesplit/calibration/reduction.py:30-32`);
  M3's `kept_for_budget` (`m3:drivesplit/policy/geometry.py:141-152`) becomes
  `n_regions - merge_count(...)`.
- Measured: M3's and M5's functions agree at every ρ ∈ [0.25, 1] at 1e-5 resolution; they can only
  differ at ρ = (m + ½)/512, where double rounding meets Python's banker's rounding. Eval grid:
  ρ = 0.85 / 0.70 / 0.50 / 0.35 → 434 / 359 / 257 / 179 LLM tokens.

### 6.4 D5d: `n_tokens_vit` convention

`n_tokens_vit` = tokens the ViT actually processed: post-ViT methods (APT, LoFi, ToMe, post-ViT
random split) log 2,050; pre-ViT methods log 4·n_llm + 2. Fix
`main:drivesplit/causal/adapters/random_split.py:13-15,147`, which logs 4 × kept although its ViT
runs on every patch (raised by M4 in PR #2).

---

## 7. D6: Scientific naming and label integrity

### 7.1 D6a: naming

- SimLingo has no ego history: `hist_len = 1` and speed is prompt text only (M4 Check C;
  `main:drivesplit/causal/ego.py:1-3`).
- Code identifiers `ES_SWAP_SPEED` / `ES_SWAP_TP` stay (ES = ego-state, already accurate); renaming
  would break resumable run ids and about 30 test references.
- Paper names: **SPEED-swap**, **TP-swap**; metric **SR_speed** = med d_regen(SPEED-swap) /
  med d_regen(CAM-blank). Log column `shortcut_ratio` → `sr_speed`.
- Delete the legacy stub `main:drivesplit/causal/interventions.py` ("ego-history" at lines 7, 71,
  100); update `drivesplit/causal/__init__.py` and `tests/test_shared_components.py`. Remove
  "E-swap" / "ego-history" from README, config comments and docs (22 occurrences on `m1:`).
- TP-swap is only meaningful in target-point mode; in command mode (audit default) it is skipped.

### 7.2 D6b: `frame_index_v2.csv`

Cause of the 1,073 mislabels: M6's `decision_lon` marks "stop" whenever "stopped" appears anywhere
in the sentence (`main:docs/m5/metrics.md:100`; 855 stop→accel, 159 stop→keep, 59 stop→slow). The
CSV itself is outside git and was not available to this review.

Columns: `frame_id, route_dir, rgb_path, speed_mps` (exact, from measurements; the old index
rounded to 2 decimals), `command, next_command, tp_x, tp_y, dist_to_command_m` (`int(|tp|)`),
`decision_lang, decision_kin, label_agree`. **`decision_lon` is removed**, so stale readers fail
loudly.

- `decision_lang`: M5 leading-verb label of the dataset commentary (`main:drivesplit/causal/labels.py`).
- `decision_kin`, from the expert's recorded speeds. Data are saved every 5 CARLA frames at 20 fps,
  i.e. 4 Hz (`sl:team_code/config.py:56,341`), so 1.0 s ahead = frame t + 4:
  - guard: frame t + 4 exists, has the **same route id**, and its timestamp satisfies
    `|dt - 1.0 s| <= 0.1 s` (if the measurement has no timestamp field, consecutive frame stems are
    required); otherwise `unknown`;
  - `stop`: v₁ < 0.5 m/s; `slow`: v₁ < v₀ − 1.0; `accel`: v₁ > v₀ + 1.0; else `keep`
    (thresholds = M5 follow-through rule C.2).
- Use: `decision_lang` for language-conditioned analyses, `decision_kin` for kinematic
  stratification.
- Tracking: generator `scripts/build_frame_index.py` (deterministic: sorted rows, no timestamps in
  output); CSV committed at `data/index/frame_index_v2.csv` (about 3.5 MB); SHA-256 in
  `config.yaml: data.frame_index_sha256`; the loader refuses a mismatching file.

---

## 8. D7: M6 deliverables (ownership confirmed 2026-12-16)

M6 (`Amr-Mohsen-Ali`) keeps all of his plan items; nothing is moved to other members. As of
2026-12-16 none of them is in git yet: the loader still raises `NotImplementedError`
(`main:drivesplit/profiling/dataloader.py:89-93`) and `frame_index.csv` exists only outside git.
The loader blocks M2's warm-start and the D1b gate, and the profiler blocks Phase-0 condition (a),
so these two come first.

| Work | Owner | Basis |
|---|---|---|
| 10K shard DataLoader + `frame_index_v2.csv` (D6b) | **M6** | may reuse M5's `main:drivesplit/causal/data.py` (selective tar extraction, frame source) and `labels.py` (leading-verb labels) |
| CUDA-event stage profiler (`T_ViT`, `T_prefill`, `T_decode`, peak VRAM) | **M6** | `main:drivesplit/profiling/cuda_profiler.py` (`StageLatencyProfiler`) wired into `SimLingoAdapter.generate`; replaces `m1:scripts/run_cuda_profile.py`, which times the vision stub only |
| Shared paired bootstrap (10,000 resamples) + Pareto plots + patch overlays | **M6** | merge M5's frame bootstrap and M3's bootstrap into one module; overlays can reuse `scripts/m3_visualize_prior.py` |
| `run_m4` (CSI, Log-Bias 4-D additive mask, attention mass) | **M4** | `docs/m4/design.md` §5.3-5.8 (moved from `docs/superpowers/specs/` in the hygiene PR) |
| D1 pre-ViT path, warm-start | **M2** | §2 |
| CARLA proxy, latency fixes, junction suite, Dev10/44 runs, integration lead, this file | **M1** | §3, §5, §10 |

Profiler stage definitions (SimLingo has no KV cache): `T_ViT` = vision path incl. `mlp1`;
`T_prefill` = first LLM forward over the prompt; `T_decode` = all later commentary forwards + the
action-query forward.

---

## 9. D8: 12 GB VRAM fit (RTX 4070 Ti)

| Item | Decision | Basis |
|---|---|---|
| Precision | bf16 for closed loop and all offline tables; fp32 only for the Phase-0 injection gate (+ 50-frame bf16 check). M4's audit default switched to bf16 (`config.yaml: calibration.audit.dtype`). Attention capture does not need fp32: the capture replay feeds the same ids to the same full-sequence action forward, eager Qwen2 computes softmax in fp32, and weights are copied to fp32 on CPU; if the bf16 replay check (`replay_ade_m`) ever fails, the frame's attention fields are skipped with a stated reason, and fp32 becomes a recorded exception here. M5's Phase-1 and grid runs still inherit fp32 from `causal.phase0.dtype` (tracked, §10.4) | agent runs bf16 (`sl:team_code/agent_simlingo.py:164,657`); M5 adapter defaults to fp32 and must be told |
| Attention kernels | **flash-attn must not be installed**; ViT `_naive_attn`, Qwen2 `eager` | SimLingo env has no flash-attn (`sl:environment.yaml`); InternVL then forces eager (`hf:modeling_internvl_chat.py:55-57`, `hf:modeling_intern_vit.py:185-186,247`) |
| HF remote code | pin `OpenGVLab/InternVL2-1B` to revision `0d75ccd…`; download into `pretrained/` | agent `snapshot_download` is unpinned (`sl:team_code/agent_simlingo.py:586-592`); raised by M4 in PR #2 |
| SimLingo beside CARLA | `torch.cuda.set_per_process_memory_fraction(0.38)` (≈ 4.5 GiB), configurable | weights ≈ 0.94 B params ≈ 1.9 GB bf16; plan measured 2.03 GB |
| Allocator | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | |
| `output_attentions` | assert `False` on the LLM and vision configs at start of G5 and G8 | the LLM forward never passes it, so it falls back to config (`sl:simlingo_training/models/language_model/llm.py:133-139`) |
| PPO | `rollout_frames: 256` is the **rollout buffer size per PPO update** (256 frames, one decision each), not rollouts per frame; SimLingo forwards one frame at a time; `minibatch_size: 64`, `ppo_epochs: 4` | `m3:config.yaml:72-74` |
| Gradient checkpointing | off; no backprop through ViT/LLM (asserted: all SimLingo params `requires_grad=False`) unless D1b's fallback triggers (then on, micro-batch 4 tiles) | |
| M2 warm-start | targets cached (128 floats/frame); head trained on pre-ViT coarse embeddings, batch 64 frames | |
| Scheduling | never run training and CARLA at the same time (GPU queue) | |
| Hard gate | G9: CARLA + SimLingo peak ≤ 11.0 GiB on every Dev10 route and the heaviest Stratified-44 town | |

```yaml
runtime:
  dtype: bfloat16
  injection_gate_dtype: float32
  torch_memory_fraction_carla: 0.38
  cuda_alloc_conf: "expandable_segments:True"
  forbid_flash_attn: true
upstream_pins:
  internvl2_revision: "0d75ccd166b1d0b79446ae6c5d1a4a667f1e6187"
```

---

## 10. D9: Git integration and repo hygiene

### 10.1 Order

1. M1 merges on GitHub, merge commits: **PR #3 (M3) → PR #2 (M4) → M2's PR** (`m2-patchifier`).
   All pairs merge cleanly; the combined tree passed 571 tests (17 skipped) on CPU.
2. After "PRs merged" is confirmed: fetch; `git switch main && git reset --hard origin/main`
   (`d0867f2` stays on `m1/carla-latency`).
3. `git switch -c m1/integration origin/main`; restore M1-owned paths (table below); commit this file
   + the hygiene changes (§10.3).
4. Delete **only** the merged remote branches `m5/causal-audit`, `m5/phase0-harness`,
   `m5/phase1-audit` (all at `c8404ed`), each after `git merge-base --is-ancestor <branch> origin/main`.
5. Keep `m1/carla-latency`, `m2-patchifier`, `m3/ppo-corridor`, `m4/logbias-baselines` until
   `m1/integration` and the follow-up PRs clear Gate 0 (§11).
6. Follow-up PRs, in order (status 2026-12-16: #2–#6 merged; this list continues from there):
   - **FU-1 (M1):** contract v2 (`NavInput`) + `check_interface` budget guards (D2, D3).
   - **FU-2 (M1):** CARLA proxy + latency fixes (D2, D4), including the junction-suite export of
     `config`, `seed`, `speed_mps` per attempt (§10.4).
   - **FU-3 (M2 + M3):** pre-ViT backend for M4's `DriveSplitAdapter` (D1, §2.3).
   - **FU-4 (M3):** policy rewire + APT fix (D1, D5b).
   - **FU-5 (M5):** `drivesplit/budget.py` + `n_tokens_vit` (D5c, D5d).
   - **FU-6 (M6):** 10K loader + `frame_index_v2.csv` (D6b), CUDA stage profiler, shared bootstrap and
     plots (D7). Loader and profiler first: they block M2's warm-start and Phase-0 condition (a).

Rejected: rebasing `m1/carla-latency` (it would replay superseded edits to M2/M3/M4/M6 files;
interactive rebase is not available in this environment).

### 10.2 M1 path ownership

| M1 keeps (`git checkout m1/carla-latency -- ...`) | Merged by hand | Takes main / teammates' version |
|---|---|---|
| `drivesplit/carla/`, `drivesplit/utils/gpu_queue.py`, `configs/workstation.env.example`, `scripts/prepare_junction_suite.py`, `scripts/run_carla_eval.py`, `scripts/workstation_queue.py`, `scripts/setup_carla_bench2drive.sh`, `scripts/setup_env.sh`, `scripts/workstation_sync.sh`, `scripts/run_cuda_profile.py` (to M3), `tests/test_carla_adapter.py`, `tests/test_route_splits_and_metrics.py` | `README.md`, `CONTRIBUTING.md`, `config.yaml` (base = main; re-add `carla.*` and the queue; drop `checks_ac`), `.gitignore`, `drivesplit/utils/__init__.py`, `drivesplit/utils/experiment_logger.py` (M1 columns + M4 Windows lock + header guard), `results/README.md`, `results/experiment_log.csv`, `tests/test_shared_components.py` | conflicting: `drivesplit/policy/{__init__,corridor_projector,drivesplit_model}.py` → M3; `drivesplit/calibration/baselines.py` → M4; `drivesplit/vision/multiscale_patchifier.py` → M2. Deleted: `drivesplit/policy/spatial_prior.py`, `drivesplit/calibration/command_audit.py`, `scripts/run_checks_ac.py`. Reverted: `drivesplit/calibration/__init__.py`, `drivesplit/vision/vanilla.py`, `drivesplit/causal/{__init__,interventions}.py`, `drivesplit/profiling/dataloader.py`, `drivesplit/interfaces.py` (rewritten in contract v2) |

### 10.3 Hygiene PR contents

1. **Tests that crash collection without SimLingo** (four files; `tests/causal/test_text_ops.py:175-178`
   was found while executing this PR and gets the same guard around `L.default_templates_dir()`): wrap the module-level
   `ensure_simlingo_importable()` in `tests/causal/simlingo_fakes.py:19-30` and
   `tests/causal/test_simlingo_adapter.py:31-33` with M4's pattern (commit `8d89ab8`):
   ```python
   try:
       ensure_simlingo_importable()
       import pytorch_lightning  # noqa: F401  (simlingo_fakes only)
   except (FileNotFoundError, ImportError):
       pytest.skip("SimLingo not found: clone third_party/simlingo", allow_module_level=True)
   ```
   and in `tests/causal/test_labels.py:133-142`:
   ```python
   def _simlingo_templates_dir():
       try:
           from drivesplit.causal.adapters.simlingo_paths import simlingo_root
           return simlingo_root() / "data" / "augmented_templates"
       except FileNotFoundError:
           return None
   _TPL = _simlingo_templates_dir()
   needs_simlingo = pytest.mark.skipif(
       _TPL is None or not (_TPL / "commentary_subsentence.json").exists(),
       reason="third_party/simlingo not cloned")
   ```
2. **Experiment-log header guard** (`m1:drivesplit/utils/experiment_logger.py:159-172`): if the file
   is not empty and its header ≠ `EXPERIMENT_LOG_COLUMNS`, raise (today new rows are appended
   misaligned).
3. **Delete:** the M5 kickoff-prompt markdown file in `docs/m5/`; `docs/m5/DriveSPLIT_Project_Plan.pdf`;
   `docs/m3/report/fig_dual_curves.png` and `docs/m3/report/fig_recall.png` (byte-identical to
   `docs/m3/verification/dual_tuning_curves.png` / `synthetic_3seeds_recall.png`, blobs `c9d92db` /
   `f3ff7c1`; repoint the `.tex`); `docs/m3/report/m3_status_report.pdf` (build output of the
   `.tex`); `docs/m3/verification/dual_tuning.json` (621 KB, regenerable with
   `scripts/m3_tune_dual.py`); `drivesplit/causal/interventions.py` (D6a).
4. **Move:** `docs/m5/DriveSPLIT Project Plan & Team Division Updated.pdf` →
   `docs/plan/DriveSPLIT_plan.pdf`; `docs/superpowers/specs/2026-12-16-m4-command-audit-baselines-design.md`
   → `docs/m4/design.md`.
5. **`.gitignore`:** replace `data/` with `data/*` + `!data/index/`; add `pretrained/`, `/*.pdf`,
   `.gpu_queue/`, `configs/workstation.env`, `lightning_logs/`, `wandb/`, `.hydra/`; drop
   `docs/superpowers/plans/`.

---

### 10.4 PR #5 (M4 offline audit) follow-ups

PR #5 merged at `d02f506` (merge `6204c66`). Fixed in the PR that carries this D1 amendment unless
marked otherwise.

| Item | Decision | Status |
|---|---|---|
| `write_frames` silently dropped missing required columns (`drivesplit/causal/io.py`) | Required columns are a parameter (`required_fields`, default M5's `FRAME_FIELDS`); a missing one raises. `RunParts` forwards it; M4's `run_m4` declares `AUDIT_ROW_FIELDS` (`drivesplit/calibration/command_audit.py`). A plain revert was rejected: M4's audit rows go through `RunParts` and do not carry M5's columns, so it would break `run_m4`. | fixed |
| M4 audit default `dtype: fp32` | `bf16` per D8; fp32 is not needed for attention capture (§9) | fixed |
| Commitment-gap loader dropped attempts with no speed (all of them if `speed_mps` was absent) | `speed_mps` is a required column; any missing or invalid `speed_mps`, distance, `config`, `seed` or `junction_id` raises with the affected junction ids (`drivesplit/calibration/closed_loop_gap.py`) | fixed |
| M1 `JunctionTrialResult` lacks `config`, `seed`, `speed_mps` (M4 contract C3, `docs/m4/phase2_contracts.md`) | add them to the export | FU-2 (M1) |
| PR #5 changed M5 code without M5 review: `drivesplit/causal/run_grid.py` (+144/−61: `--m4` / `--final` modes, resume rebuilds a missing `summary.json`, log de-duplication, M4 adapters as default cell models), `drivesplit/causal/adapters/simlingo_adapter.py` (`_action_from` moves head outputs to CPU under deterministic CUDA because the pinned torch has no deterministic CUDA `cumsum`), `checkpoint.py`, `io.py`, `phase1.py` (mask fallback via `free_mask`) | M5 (Yassin) reviews these before his next PR; relayed by M1 | open |
| M5 Phase-1 and grid runs inherit `fp32` from `causal.phase0.dtype` | set `causal.phase1.dtype` / `causal.grid.dtype: bf16` explicitly, keep Phase 0 at fp32 (D8); M5's call since it owns those runs | open (M5) |

## 11. Phase-0 closure gate (RTX 4070 Ti, after the merges)

Plan conditions: (a) → G5, (b) → G8, (c) → G3, (d) → G2.

| Gate | Command | Pass if |
|---|---|---|
| G0 environment | `python scripts/m5_preflight.py` (+ new checks) | exit 0; `import flash_attn` fails; InternVL2 revision = `0d75ccd`; SimLingo = `743b243` |
| G1 tests | `PYTHONPATH=. pytest -q`; `M5_RUN_GPU=1 pytest -q tests/causal tests/calibration` | 0 failures |
| G2 Checks A–C | `python scripts/m4_checks.py --hydra-config <ckpt>/.hydra/config.yaml` | exit 0 |
| G3 injection | `python -m drivesplit.causal.run_audit` (1,000 frames, fp32); then `causal.phase0.dtype=bf16 causal.phase0.num_frames=50` | string level ≥ 99.0 % on both path and speed waypoints; id level 100 %; bf16 logged |
| G4 ρ contract | `M5_RUN_GPU=1 pytest -q tests/vision/test_previt_rho1.py` | ρ = 1 `torch.equal` on 50 frames; ρ ∈ {0.7, 0.5, 0.35} → n_llm = 359 / 257 / 179, n_vit = 4·n_llm + 2 |
| G5 profiler | `python scripts/run_cuda_profile.py --method vanilla --rho 1.0 --frames 200 --warmup 10 --log-csv`, in two variants: **CoT on** (agent default) and **action-only** (prompt + action queries, one forward, no commentary); repeat with `--method drivesplit --rho 0.5` | `output_attentions` asserted False; p50 and p95 for `T_ViT`, `T_prefill`, `T_decode` logged for both variants; ViT share of CoT-on total ≥ 10 % at p50; DriveSPLIT ρ = 0.5 `T_ViT` ≤ 0.60 × vanilla. If the share is < 10 %, the claim of wall-clock gains over post-ViT baselines is dropped. **If `T_ViT` > 0.60 ×, first diagnostic:** the two sequential batch-1 tile launches in `encode_previt` |
| G6 latency wrapper | `python scripts/verify_latency_wrapper.py --delay-ms 500 --speed-mps 15 --mode blocking` | d = 10; inference exactly at ticks 0, 10, 20, …; frame 0's command applied from tick 10, frame 10's inference starts at tick 10; `agent.step == tick + 1`; one `tick()` call and one `metric_info` entry per tick; `agent.control` == applied command every tick |
| G7 CARLA fidelity | `pytest -q -m carla tests/test_carla_proxy.py` (200 ticks, one Dev10 route) | vanilla through the proxy: prompt ids and both masks `torch.equal` to the stock prompt; controls bit-identical to the stock agent |
| G8 Dev10 | `python scripts/run_carla_eval.py --split dev10 --method vanilla --rho 1.0 --eval-mode standard --seeds 42 43 44 --launch-carla`; same with `--eval-mode latency_injected` | `output_attentions` asserted False; all 30 runs finish without stack errors; DS / SR / RC / IS logged with seed std |
| G9 VRAM | `nvidia-smi --query-gpu=memory.used --format=csv -lms 1000` during G8 + one heaviest-town Stratified-44 route | peak ≤ 11,264 MiB |
| G10 logging | header check over `results/experiment_log.csv` | every run above has a row; header == `EXPERIMENT_LOG_COLUMNS` |

---

## 12. Change log

| Date | Change |
|---|---|
| 2026-12-16 | Initial lock (review of 16 Dec). |
| 2026-12-16 | Approval adjustments: (1) `encode_previt` fully vectorised, one host sync per frame (§2.3, now §2.4); (2) proxy `__getattr__` delegation, ids + both masks edited with `<img>`/`</img>` preserved and stock-identical at ρ = 1, `tick()` side-effect audit, blocking schedule asserted (§3.2, §3.3, §5.2, §5.3); (3) memory fraction 0.30 → 0.38, `output_attentions=False` asserted in G5/G8, PPO K = rollout buffer (§9); (4) G5 logs CoT-on and action-only breakdowns, tile-launch diagnostic (§11); (5) `t+4` lookup guarded by route id and `dt ≈ 1.0 s` (§7.2); (6) Git order and branch-safety limits (§10.1). |
| 2026-12-16 | Added from the PR descriptions and code verification: Bench2Drive `metric_info` gap on held ticks (§5.3); `n_tokens_vit` convention (D5d); third and fourth test files needing a SimLingo skip guard (§10.3); `main` stays unprotected, no PR comments (§0). |
| 2026-12-16 | D1 amended: DriveSPLIT is delivered as a backend for M4's `DriveSplitAdapter` (`select_mask` + `encode` → `SplitEncoding(tokens, area_k, n_tokens_vit)`), no separate pre-ViT adapter; `merged_mask` (tile-major, True = merged) is the only mask that crosses an interface, and `encode_previt` is specified on it (`not merged.any()` → vanilla shortcut, `keep = ~merged` derived inside) (§2.3, §2.4, §2.6, D3 aux key). PR #5 follow-ups recorded and partly fixed (§10.4); D8 precision row updated; follow-up PRs renamed FU-1…FU-5 (§10.1). |
| 2026-12-16 | D7 reversed: M6 keeps all his plan items (10K loader, frame index v2, CUDA stage profiler, shared statistics); nothing moves to M3 or M5. FU-5 split into FU-5 (M5: budget module, `n_tokens_vit`) and FU-6 (M6). D3 contract v2 merged (PR #8) with a staged migration: integer tensors and `None` raise; raw float target points convert with a `FutureWarning` until FU-3, then raise. |
