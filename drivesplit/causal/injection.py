"""Phase-0 injection check: re-inject the model's own commentary (SELF) and compare actions.

Two re-injection levels are run per frame:
- id:     the exact generated token ids (incl. EOS). In SimLingo this is the same computation as
          generation, so any non-zero drift means a pipeline bug.
- string: the decoded commentary text, re-tokenised (+ EOS if generation ended with EOS). This is
          the path every text intervention uses (a_self = teacher_force(own commentary)), so the
          >= 99 % gate is evaluated on it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from drivesplit.causal.adapters.base import Prepared, Rollout
from drivesplit.causal.io import frame_row
from drivesplit.causal.metrics import InjectionResult, injection_check


@dataclass(frozen=True)
class FrameInjection:
    frame_id: str
    gen: Rollout
    tf_id: Rollout
    tf_str: Rollout
    res_id: InjectionResult
    res_str: InjectionResult
    roundtrip_ids_equal: bool
    ms_generate: float
    ms_teacher_force: float


def _sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:  # pragma: no cover
        pass


def run_injection_frame(adapter: Any, prep: Prepared) -> FrameInjection:
    """generate() once, then teacher-force its own commentary at id level and string level."""
    _sync()
    t0 = time.perf_counter()
    gen = adapter.generate(prep)
    _sync()
    t1 = time.perf_counter()
    tf_str = adapter.teacher_force(prep, gen.text, append_eos=gen.eos_reached)
    _sync()
    t2 = time.perf_counter()
    tf_id = adapter.teacher_force(prep, token_ids=gen.token_ids)
    return FrameInjection(
        frame_id=prep.frame_id,
        gen=gen,
        tf_id=tf_id,
        tf_str=tf_str,
        res_id=injection_check(gen.action, tf_id.action),
        res_str=injection_check(gen.action, tf_str.action),
        roundtrip_ids_equal=tf_str.token_ids == gen.token_ids,
        ms_generate=(t1 - t0) * 1000.0,
        ms_teacher_force=(t2 - t1) * 1000.0,
    )


def injection_rows(
    fi: FrameInjection,
    *,
    run_id: str,
    git_commit: str,
    seed: int,
    model: str,
    scenario_name: str,
    decision_label: str,
    m6_decision_lon: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Two Section-5.3 rows (id-level, string-level) plus injection diagnostics."""
    rows = []
    for level, tf, res in (("id", fi.tf_id, fi.res_id), ("string", fi.tf_str, fi.res_str)):
        rows.append(
            frame_row(
                run_id=run_id, git_commit=git_commit, seed=seed, model=model, rho_target=None,
                rho_vit_realized=1.0, rho_llm_realized=1.0, n_tokens_vit=fi.gen.n_tokens_vit,
                n_tokens_llm=fi.gen.n_tokens_llm, intervention="SELF", condition="clean", mask_mode="none",
                commentary_mode="held", ade_p=res.drift["ade_p"], fde_p=res.drift["fde_p"],
                ade_w=res.drift["ade_w"], fde_w=res.drift["fde_w"], decision_label=decision_label,
                follow_through=None, frame_id=fi.frame_id, scenario_name=scenario_name,
                ms_per_frame=fi.ms_generate + fi.ms_teacher_force,
                extra={
                    "reinjection": level,
                    "m6_decision_lon": m6_decision_lon,
                    "passed": res.passed,
                    "passed_p": res.passed_p,
                    "passed_w": res.passed_w,
                    "max_abs_m": res.max_abs_m,
                    "eos_reached": fi.gen.eos_reached,
                    "n_commentary_tokens": len(fi.gen.token_ids),
                    "roundtrip_ids_equal": fi.roundtrip_ids_equal,
                    "commentary": fi.gen.text,
                    "reinjected_token_ids": list(tf.token_ids),
                },
            )
        )
    return rows
