# M3 evaluation summary

**Synthetic scenes: this checks M3's mechanics, it is not a driving result.**

Frames: 279; small hazards scored: 758; recall threshold: 0.5

## Budget control (expected-count mode; threshold mode for reference)

| target rho | mean realised | budget error | mean frame error | threshold-mode error |
|---|---|---|---|---|
| 0.70 | 0.686 | 0.0135 | 0.0138 | 0.0693 |
| 0.50 | 0.492 | 0.0078 | 0.0112 | 0.0537 |
| 0.35 | 0.339 | 0.0109 | 0.0144 | 0.0375 |

Plan target budget error < 0.03: **PASS** (worst 0.0135 at rho 0.7)

## Small-hazard fine recall (matched budget)

| rho | method | recall | 95% CI | mean fine share |
|---|---|---|---|---|
| 0.70 | policy_expected | 1.000 | [1.000, 1.000] | 1.000 |
| 0.70 | policy_exact | 1.000 | [1.000, 1.000] | 1.000 |
| 0.70 | uniform | 0.508 | [0.472, 0.545] | 0.513 |
| 0.70 | entropy | 0.996 | [0.991, 1.000] | 0.995 |
| 0.70 | random | 0.586 | [0.543, 0.628] | 0.596 |
| 0.70 | prior | 1.000 | [1.000, 1.000] | 1.000 |
| 0.50 | policy_expected | 1.000 | [1.000, 1.000] | 1.000 |
| 0.50 | policy_exact | 1.000 | [1.000, 1.000] | 1.000 |
| 0.50 | uniform | 0.445 | [0.407, 0.482] | 0.449 |
| 0.50 | entropy | 0.894 | [0.874, 0.914] | 0.870 |
| 0.50 | random | 0.319 | [0.279, 0.360] | 0.321 |
| 0.50 | prior | 0.995 | [0.989, 0.999] | 0.996 |
| 0.35 | policy_expected | 1.000 | [1.000, 1.000] | 0.999 |
| 0.35 | policy_exact | 1.000 | [1.000, 1.000] | 0.999 |
| 0.35 | uniform | 0.307 | [0.274, 0.341] | 0.270 |
| 0.35 | entropy | 0.504 | [0.455, 0.552] | 0.478 |
| 0.35 | random | 0.124 | [0.097, 0.153] | 0.128 |
| 0.35 | prior | 0.851 | [0.830, 0.871] | 0.850 |

Plan target at rho 0.5: policy (exact) minus best of uniform / APT (entropy) = 10.6 points, 95% CI [8.6, 12.6]; required >= 8: **PASS** (CI lower bound >= 8: yes)
