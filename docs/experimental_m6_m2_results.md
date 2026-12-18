# M6-reused M2 comparison results

Original M6 notebook: `amr120230247/clara-10000-frame`, Version 1

Kaggle comparison kernel: `amr120230247/drivesplit-m6-m2-reuse-validation-v2`, Version 3

The completed run used the original M6 cohort and settings: seed 42, 100
frames, batch size 1, 20 warm-ups, FP16, eager attention, Tesla T4, and
FlashAttention disabled. It used SimLingo source revision
`743b243afd6cf5ff51b9fa1f8cac86f22d569684` and checkpoint revision
`26c7c89e797d4e25bbf640013317af8da26a5454`.

| mode | pre-ViT tokens/tile | LLM image tokens | patchifier ms | vision ms | prefill ms | decode ms | total ms | FPS | peak allocated MB | path ADE | path FDE | speed ADE | speed FDE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vanilla | 1024* | 512* | — | 145.75 | 77.92 | 1652.30 | 1997.75 | 0.4996 | 2073.80 | — | — | — | — |
| dense-14 | 1024 | 512 | 146.39 | 141.86 | 77.09 | 1652.24 | 1998.08 | 0.4995 | 2073.81 | 0 | 0 | 0 | 0 |
| adaptive 1.00 | 1024 | 512 | 778.53 | 118.75 | 67.78 | 1640.45 | 2609.14 | 0.3827 | 2174.31 | 0.0020 | 0.0043 | 0.0188 | 0.0385 |
| adaptive 0.85 | 871 | 512 | 667.15 | 70.22 | 67.95 | 1654.29 | 2512.42 | 0.3973 | 2174.31 | 0.3655 | 0.6541 | 1.6338 | 3.2643 |
| adaptive 0.70 | 718 | 512 | 593.14 | 63.07 | 67.65 | 1792.81 | 2579.02 | 0.3871 | 2174.33 | 0.5154 | 0.9438 | 3.0028 | 6.2917 |
| adaptive 0.50 | 511 | 512 | 481.39 | 33.69 | 67.10 | 1777.59 | 2450.83 | 0.4073 | 2171.49 | 0.5920 | 1.1023 | 3.2988 | 7.0800 |
| adaptive 0.35 | 358 | 512 | 414.94 | 26.23 | 67.31 | 1688.48 | 2293.28 | 0.4353 | 2171.46 | 0.7372 | 1.3016 | 3.5073 | 7.5486 |

The `*` vanilla counts come from the completed M6 baseline run under the
same checkpoint and two-tile projection contract. The current comparison
runner intentionally bypasses the DriveSPLIT hook for vanilla, so its
`vision_stats` object is empty; the current M2 paths directly observed 512
LLM image tokens and recorded the pre-ViT counts above.

Pre-ViT compression is therefore approximately 15.0%, 29.9%, 50.1%, and
65.0% at rho 0.85, 0.70, 0.50, and 0.35 respectively. LLM compression is
0% for every M2 mode because the current projection adapter preserves 512
projected tokens.

All seven 100-frame records contain unique frame IDs and generated
reasoning. The comparison vanilla IDs exactly match the first 100 IDs in the
completed 10,000-frame M6 prediction archive. The five-frame smoke test also
passed for vanilla, dense-14, and adaptive rho 0.70. The downloadable archive is
`dist/DriveSPLIT-M6-M2-comparison-results.zip` with SHA-256
`5937d8174246fe0dce0ab5775dc95db35f5c948749fcb9032fa96dd4e00e2378`.
