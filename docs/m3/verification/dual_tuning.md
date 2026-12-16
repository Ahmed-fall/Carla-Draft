# Dual step size, dual form and clip ratio (plan work item 4)

Synthetic scenes on CPU, 120 PPO updates, 128 frames per rollout, held-out frames, one seed (42). Budget error = |P_bar - rho| in expected-count mode; target < 0.03. Recall at rho = 0.5 for the policy at matched budget. These settings check budget-control dynamics; they are re-checked on SimLingo on the workstation.

| setting | dual form | eta | c (augmented) | clip | err 0.70 | err 0.50 | err 0.35 | pass | train tail signed err | recall 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| plan_literal | inequality | 0.05 | 0.0 | 0.2 | 0.3526 | 0.1699 | 0.0300 | FAIL | -0.2632 | 1.000 |
| ineq_eta1 | inequality | 1.0 | 0.0 | 0.2 | 0.0572 | 0.0070 | 0.0084 | FAIL | -0.0459 | 1.000 |
| eq_eta0.05 | equality | 0.05 | 0.0 | 0.2 | 0.2174 | 0.1701 | 0.0333 | FAIL | +0.0197 | 1.000 |
| eq_eta0.5 | equality | 0.5 | 0.0 | 0.2 | 0.1060 | 0.0003 | 0.0234 | FAIL | -0.0538 | 1.000 |
| eq_eta1 | equality | 1.0 | 0.0 | 0.2 | 0.1336 | 0.0112 | 0.0076 | FAIL | -0.0924 | 1.000 |
| eq_eta2 | equality | 2.0 | 0.0 | 0.2 | 0.0735 | 0.0265 | 0.0061 | FAIL | +0.1561 | 1.000 |
| eq_eta1_clip0.1 | equality | 1.0 | 0.0 | 0.1 | 0.1747 | 0.0675 | 0.0076 | FAIL | -0.0839 | 1.000 |
| eq_eta1_clip0.3 | equality | 1.0 | 0.0 | 0.3 | 0.0280 | 0.0789 | 0.0768 | FAIL | -0.0328 | 1.000 |
| eq_eta0.05_c5 | equality | 0.05 | 5.0 | 0.2 | 0.0648 | 0.0813 | 0.0171 | FAIL | -0.0741 | 1.000 |
| eq_eta0.5_c5 | equality | 0.5 | 5.0 | 0.2 | 0.0147 | 0.0181 | 0.0113 | PASS | -0.0088 | 1.000 |
| eq_eta1_c2 | equality | 1.0 | 2.0 | 0.2 | 0.0078 | 0.0212 | 0.0113 | PASS | +0.0089 | 1.000 |
| eq_eta1_c5 | equality | 1.0 | 5.0 | 0.2 | 0.0120 | 0.0043 | 0.0022 | PASS | +0.0024 | 1.000 |
| eq_eta1_c10 | equality | 1.0 | 10.0 | 0.2 | 0.0010 | 0.0010 | 0.0005 | PASS | +0.0003 | 1.000 |
| eq_eta1_c5_clip0.1 | equality | 1.0 | 5.0 | 0.1 | 0.0036 | 0.0037 | 0.0200 | PASS | -0.0106 | 1.000 |
| eq_eta1_c5_clip0.3 | equality | 1.0 | 5.0 | 0.3 | 0.0268 | 0.0115 | 0.0302 | FAIL | -0.0061 | 1.000 |
| ineq_eta1_c5 | inequality | 1.0 | 5.0 | 0.2 | 0.0144 | 0.0001 | 0.0025 | PASS | -0.0039 | 1.000 |
| ineq_eta1_c10 | inequality | 1.0 | 10.0 | 0.2 | 0.0152 | 0.0004 | 0.0013 | PASS | -0.0060 | 1.000 |
