# M3 results across seeds (synthetic_3seeds)

**Synthetic scenes on CPU: verifies M3's mechanics, not a driving result.**

Runs: m3_synth_s42, m3_synth_s43, m3_synth_s44. Held-out frames per run: 279, 279, 279; small hazards: 758, 758, 758.

## Budget control error |P_bar - rho| (expected-count mode; target < 0.03)

| rho | per seed | mean | max |
|---|---|---|---|
| 0.70 | 0.0158, 0.0085, 0.0135 | 0.0126 | 0.0158 |
| 0.50 | 0.0004, 0.0105, 0.0078 | 0.0062 | 0.0105 |
| 0.35 | 0.0160, 0.0052, 0.0109 | 0.0107 | 0.0160 |

## Small-hazard fine recall at matched budget (mean over seeds, [min, max])

| rho | policy_expected | policy_exact | uniform | entropy | random | prior |
|---|---|---|---|---|---|---|
| 0.70 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.508 [0.508, 0.508] | 0.996 [0.996, 0.996] | 0.616 [0.586, 0.644] | 1.000 [1.000, 1.000] |
| 0.50 | 0.999 [0.997, 1.000] | 0.999 [0.997, 1.000] | 0.445 [0.445, 0.445] | 0.894 [0.894, 0.894] | 0.311 [0.298, 0.319] | 0.995 [0.995, 0.995] |
| 0.35 | 0.996 [0.992, 1.000] | 0.995 [0.989, 1.000] | 0.307 [0.307, 0.307] | 0.504 [0.504, 0.504] | 0.117 [0.112, 0.124] | 0.851 [0.851, 0.851] |

## Plan checks per seed

| run | budget < 0.03 (worst) | margin at rho 0.5 vs best of uniform / APT (95 % CI) | +8 points |
|---|---|---|---|
| m3_synth_s42 | PASS (0.0160) | 10.3 [8.3, 12.4] vs entropy | PASS |
| m3_synth_s43 | PASS (0.0105) | 10.6 [8.6, 12.6] vs entropy | PASS |
| m3_synth_s44 | PASS (0.0135) | 10.6 [8.6, 12.6] vs entropy | PASS |

## Reading

* Budget control: every seed and every target is inside the 0.03 tolerance (worst 0.0160), with the
  dynamic expected-count mode, i.e. each frame chooses its own count and the mean tracks rho.
* Recall: at rho = 0.5 the policy beats the best of uniform resizing and APT (APT here) by 10.3-10.6
  points, and the 95 % CI lower bound is above 8 on every seed. APT spends tokens on high-texture
  distractors; uniform resizing ignores where hazards are.
* Caveat: in these scenes relevance is defined by the commanded path, which the hand-built prior
  encodes, so the prior alone is already strong at generous budgets (0.995 at rho = 0.5). The learned
  policy adds most where the budget is tight: 0.995 vs 0.851 for the prior at rho = 0.35. On real
  SimLingo frames the reward is waypoint drift, not this recall, so this ordering has to be re-measured.
* Baselines are deterministic and all seeds use the same 1,500 scenes and held-out split, so baseline
  numbers are identical across seeds; only the policy's training randomness varies.
