"""Measure waypoint drift and command sensitivity on a matched junction frame."""

import json
import math
import time

import numpy as np
import torch

from drivesplit.calibration.attention import capture_attention
from drivesplit.calibration.cost import kv_cache_mb, llm_prefill_tflops
from drivesplit.calibration.log_bias import area_k_of, image_slot_positions
from drivesplit.calibration.oracle import d_feas, oracle_separation
from drivesplit.causal.adapters.simlingo_adapter import IMG_CONTEXT_TOKEN
from drivesplit.causal.command import JUNCTION_COMMANDS, swap_command
from drivesplit.causal.metrics import ade_fde

JUNCTION_SWAPS = {c: tuple(s for s in JUNCTION_COMMANDS if s != c) for c in JUNCTION_COMMANDS}
# Columns every saved audit row carries, skipped frames included: audit_frame's row_base plus the
# provenance run_m4 adds. frames.parquet refuses to be written without them.
AUDIT_ROW_FIELDS = ("run_id", "git_commit", "method", "seed", "rho_target", "frame_id", "scenario",
                    "command", "speed", "skip_reason")


def command_span(ids_a, ids_b):
    """Return the changed token interval in the first prompt, accounting for length changes."""
    start = 0
    limit = min(len(ids_a), len(ids_b))
    while start < limit and ids_a[start] == ids_b[start]:
        start += 1
    suffix = 0
    while suffix < limit - start and ids_a[-suffix - 1] == ids_b[-suffix - 1]:
        suffix += 1
    return start, len(ids_a) - suffix


def _attention_fields(adapter, prep, swaps, gen, threshold):
    n_queries = gen.action.q_p.shape[-2] + gen.action.q_w.shape[-2]
    with capture_attention(adapter.model, query_count=n_queries) as recorder:
        recorder.arm()
        replay = adapter.teacher_force(prep, token_ids=gen.token_ids)
    if any(not ade_fde(getattr(replay.action, key), getattr(gen.action, key))[0] < threshold
           for key in ("q_p", "q_w")):
        return {"skip_reason": "attention replay mismatch"}
    ids = prep.prompt_ids[0].tolist()
    spans = [command_span(ids, swap.prompt_ids[0].tolist()) for swap in swaps]
    start, end = min(lo for lo, _ in spans), max(hi for _, hi in spans)
    if start == end:
        return {"skip_reason": "command span is empty"}
    image = image_slot_positions(prep.prompt_ids, adapter.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN))
    cmd_mass, img_mass = [], []
    for weights in recorder.weights:
        cmd_mass.append(float(weights[..., start:end].sum(dim=-1).mean()))
        img_mass.append(float(weights[..., image].sum(dim=-1).mean()))
    return {"attn_cmd": float(np.mean(cmd_mass[-8:])), "attn_img": float(np.mean(img_mass[-8:])),
            "attn_cmd_by_layer": json.dumps(cmd_mass), "attn_img_by_layer": json.dumps(img_mass)}


def _coords(action, key):
    value = getattr(action, key)
    if isinstance(value, torch.Tensor):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value).reshape(-1, 2)


def audit_frame(adapter, record, *, ref_action, cfg, capture):
    """Run true and swapped commands with regenerated and held commentary."""
    command = int(record.command)
    row_base = {"frame_id": record.frame_id, "scenario": record.scenario, "method": adapter.name,
                "command": command, "speed": record.speed, "skip_reason": None}
    if command not in JUNCTION_SWAPS:
        return [{**row_base, "skip_reason": "not a junction command"}]
    oracle = cfg["calibration"]["oracle"]
    corridor = cfg["policy"]["corridor"]
    d = getattr(record, "junction_distance_m", None)
    if d is None:
        d = math.hypot(*record.target_point)
    row_base.update(d_junction_m=d, d_feas_m=d_feas(
        record.speed, corridor["reaction_time_s"], corridor["max_decel_mps2"], oracle["v_turn_mps"]))

    device = getattr(adapter, "device", torch.device("cpu"))

    def evaluate(prep, fn, **kwargs):
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        rollout = fn(prep, **kwargs)
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        return rollout, (time.perf_counter() - start) * 1000

    def row(prep, rollout, elapsed, mode):
        run_command = prep.navigation[0]
        x, y = _coords(rollout.action, "q_p")[-1]
        full_tokens = getattr(adapter, "full_tokens", adapter.num_image_tokens)
        seq_len = prep.prompt_ids.shape[-1]
        area = area_k_of(getattr(adapter, "inner", adapter))
        result = {**row_base, "run_command": run_command, "commentary_mode": mode,
                  "x_end": float(x), "y_end": float(y), "ms": elapsed,
                  "rho_target": getattr(adapter, "rho", 1.0), "n_tokens_llm": rollout.n_tokens_llm,
                  "rho_llm_realized": rollout.n_tokens_llm / full_tokens,
                  "max_area_k": 1 if area is None else int(area.max()),
                  "oracle_sep_m": oracle_separation(command, run_command, d, oracle["turn_radius_m"],
                                                    oracle["path_length_m"]),
                  "llm_tflops": llm_prefill_tflops(seq_len),
                  "kv_cache_mb": kv_cache_mb(seq_len, bytes_per_el=prep.pixel_values.new_empty(
                      (), dtype=adapter.dtype).element_size())}
        for metric in ("p", "w"):
            key = f"q_{metric}"
            ade, fde = ((None, None) if ref_action is None else
                        ade_fde(_coords(rollout.action, key), _coords(ref_action, key)))
            result[f"ade_{metric}"], result[f"fde_{metric}"] = ade, fde
        return result

    prep = adapter.prepare(record)
    swaps = [swap_command(adapter, prep, s) for s in JUNCTION_SWAPS[command]]
    gen, elapsed = evaluate(prep, adapter.generate)
    if ref_action is None and adapter.name == "vanilla":
        ref_action = gen.action
    true_row = row(prep, gen, elapsed, "regen")
    true_row.update(q_p=json.dumps(_coords(gen.action, "q_p").tolist()),
                    q_w=json.dumps(_coords(gen.action, "q_w").tolist()))
    if capture:
        true_row.update(_attention_fields(adapter, prep, swaps, gen, cfg["calibration"]["audit"]["replay_ade_m"]))
    rows = [true_row]
    for swap in swaps:
        rollout, elapsed = evaluate(swap, adapter.generate)
        rows.append(row(swap, rollout, elapsed, "regen"))
        rollout, elapsed = evaluate(swap, adapter.teacher_force, token_ids=gen.token_ids)
        rows.append(row(swap, rollout, elapsed, "held"))
    return rows
