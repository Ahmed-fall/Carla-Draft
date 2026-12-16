# M3 evaluation summary

**Synthetic scenes: this checks M3's mechanics, it is not a driving result.**

Frames: 279; small hazards scored: 758; recall threshold: 0.5

## Budget control (expected-count mode; threshold mode for reference)

| target rho | mean realised | budget error | mean frame error | threshold-mode error |
|---|---|---|---|---|
| 0.70 | 0.684 | 0.0158 | 0.0161 | 0.0483 |
| 0.50 | 0.500 | 0.0004 | 0.0069 | 0.0489 |
| 0.35 | 0.366 | 0.0160 | 0.0164 | 0.0229 |

Plan target budget error < 0.03: **PASS** (worst 0.0160 at rho 0.35)

## Small-hazard fine recall (matched budget)

| rho | method | recall | 95% CI | mean fine share |
|---|---|---|---|---|
| 0.70 | policy_expected | 1.000 | [1.000, 1.000] | 1.000 |
| 0.70 | policy_exact | 1.000 | [1.000, 1.000] | 1.000 |
| 0.70 | uniform | 0.508 | [0.471, 0.544] | 0.513 |
| 0.70 | entropy | 0.996 | [0.991, 1.000] | 0.995 |
| 0.70 | random | 0.619 | [0.576, 0.662] | 0.610 |
| 0.70 | prior | 1.000 | [1.000, 1.000] | 1.000 |
| 0.50 | policy_expected | 0.997 | [0.993, 1.000] | 0.999 |
| 0.50 | policy_exact | 0.997 | [0.993, 1.000] | 0.999 |
| 0.50 | uniform | 0.445 | [0.406, 0.483] | 0.449 |
| 0.50 | entropy | 0.894 | [0.874, 0.914] | 0.870 |
| 0.50 | random | 0.317 | [0.278, 0.357] | 0.324 |
| 0.50 | prior | 0.995 | [0.989, 0.999] | 0.996 |
| 0.35 | policy_expected | 0.992 | [0.985, 0.997] | 0.993 |
| 0.35 | policy_exact | 0.989 | [0.982, 0.996] | 0.990 |
| 0.35 | uniform | 0.307 | [0.274, 0.341] | 0.270 |
| 0.35 | entropy | 0.504 | [0.456, 0.552] | 0.478 |
| 0.35 | random | 0.112 | [0.086, 0.140] | 0.114 |
| 0.35 | prior | 0.851 | [0.830, 0.871] | 0.850 |

Plan target at rho 0.5: policy (exact) minus best of uniform / APT (entropy) = 10.3 points, 95% CI [8.3, 12.4]; required >= 8: **PASS** (CI lower bound >= 8: yes)
