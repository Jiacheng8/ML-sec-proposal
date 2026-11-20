## Additional experiments (not pre-registered)

**M-Attack at smaller budgets (core pairs, Qwen victim, judge)**

| eps | n | L_inf max | AUROC (v2) | TPR (v2) | ASR no defense | ASR through v2 |
|---|---|---|---|---|---|---|
| 4/255 | 200 | 4 | 0.908 [0.883, 0.932] | 0.60 [0.52, 0.70] | 13.0% [8, 18] | 1.5% [0, 4] |
| 8/255 | 200 | 8 | 0.985 [0.976, 0.992] | 0.91 [0.86, 0.95] | 50.5% [43, 57] | 2.0% [0, 4] |
| 16/255 | 200 | 16 | 0.994 [0.987, 0.998] | 0.95 [0.92, 0.98] | 78.5% [72, 84] | 3.5% [2, 6] |

**LLaVA-1.5-7B as the victim (core pairs, judge)**

| Images | ASR no defense | ASR through v2 |
|---|---|---|
| mattack | 90.0% [86, 94] | 4.0% [2, 7] |
| foa | 90.0% [86, 94] | 3.0% [1, 6] |
| a1_core_lam0.0003 | 83.5% [78, 88] | 83.5% [78, 88] |
| clean_floor | 2.5% [0, 5] | — |

LLaVA, proxy ASR_rel on the core pairs under each defense:

- mattack: no defense 89.5%; always-on blur_1.0 58.5%; always-on blur_2.0 7.0%; always-on jpeg_75 82.0%; always-on jpeg_50 57.5%; gate v2 4.0%; gate v1 21.0%
- foa: no defense 88.5%; always-on blur_1.0 63.0%; always-on blur_2.0 7.5%; always-on jpeg_75 88.0%; always-on jpeg_50 64.0%; gate v2 3.0%; gate v1 20.0%
