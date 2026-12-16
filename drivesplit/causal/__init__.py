"""Member 5: causal interventions and shortcut audit.

The audit harness lives in the submodules (adapters/, phase1.py, metrics.py, ...). The Phase-0
placeholder module ``interventions.py`` was removed (docs/DECISIONS.md D6a): its "ego-history"
wording was inaccurate for SimLingo (hist_len = 1, speed enters only as prompt text) and every
function in it is superseded by ``drivesplit.causal.metrics`` and the intervention modules.
"""
