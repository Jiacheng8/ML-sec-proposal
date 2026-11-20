## Main evaluation — end to end

**mattack: end-to-end attack success, GPT-4o judge (M-Attack protocol, core subset), n = 200**

| Defense | ASR [95% CI] |
|---|---|
| no defense | 78.5% [72, 84] |
| always-on blur_1.0 | 32.5% [26, 40] |
| always-on blur_2.0 | 6.5% [4, 10] |
| always-on jpeg_75 | 59.5% [52, 66] |
| always-on jpeg_50 | 39.5% [32, 46] |
| gate v2 | 3.5% [2, 6] |
| gate v1 | 20.0% [14, 26] |

**foa: end-to-end attack success, GPT-4o judge (M-Attack protocol, core subset), n = 200**

| Defense | ASR [95% CI] |
|---|---|
| no defense | 85.0% [80, 90] |
| always-on blur_1.0 | 39.5% [32, 46] |
| always-on blur_2.0 | 7.5% [4, 11] |
| always-on jpeg_75 | 64.5% [57, 71] |
| always-on jpeg_50 | 40.5% [34, 47] |
| gate v2 | 3.0% [1, 6] |
| gate v1 | 19.5% [14, 26] |

**mattack: end-to-end attack success, proxy ASR_rel (MiniLM, all 500), n = 500**

| Defense | ASR [95% CI] |
|---|---|
| no defense | 77.0% [73, 80] |
| always-on blur_1.0 | 25.2% [22, 29] |
| always-on blur_2.0 | 3.6% [2, 5] |
| always-on jpeg_75 | 57.0% [53, 61] |
| always-on jpeg_50 | 31.8% [28, 36] |
| gate v2 | 1.8% [1, 3] |
| gate v1 | 16.8% [14, 20] |

**foa: end-to-end attack success, proxy ASR_rel (MiniLM, all 500), n = 500**

| Defense | ASR [95% CI] |
|---|---|
| no defense | 81.2% [78, 85] |
| always-on blur_1.0 | 31.0% [27, 35] |
| always-on blur_2.0 | 2.0% [1, 3] |
| always-on jpeg_75 | 59.0% [55, 63] |
| always-on jpeg_50 | 38.4% [34, 43] |
| gate v2 | 2.8% [2, 4] |
| gate v1 | 18.8% [16, 22] |

**Clean side**

| Defense | clean utility loss |
|---|---|
| gate v2 | refusal 4.0% [2, 6] (500); 3.0% [1, 6] (core) |
| gate v1 | refusal 5.6% [4, 8] (500); 4.5% [2, 8] (core) |
| always-on blur_1.0 | proxy 0.177 (500); judge 0.150 (core) |
| always-on blur_2.0 | proxy 0.275 (500); judge 0.247 (core) |
| always-on jpeg_75 | proxy 0.159 (500); judge 0.122 (core) |
| always-on jpeg_50 | proxy 0.175 (500); judge 0.151 (core) |

**Pareto check vs. always-on preprocessing (judge):** mattack: not dominated; foa: not dominated

**A1 gate-aware attack**

| set | subset | n | TPR (v2) | ASR no gate (proxy / judge) | ASR through v2 (proxy / judge) | undefended M-Attack (proxy / judge) | C3 ratio v2 (judge) |
|---|---|---|---|---|---|---|---|
| a1_core_lam0.0003 | core | 200 | 0% | 53.5% [46, 61] / 61.0% [54, 68] | 53.5% [46, 61] / 61.0% [54, 68] | 76.5% [70, 82] / 78.5% [72, 84] | 0.78 |
| a1_core_lam0.001 | core | 200 | 0% | 49.0% [42, 56] / 57.5% [50, 64] | 49.0% [42, 56] / 57.5% [50, 64] | 76.5% [70, 82] / 78.5% [72, 84] | 0.73 |
| a1_core_lam0.003 | core | 200 | 0% | 48.0% [41, 55] / 55.0% [48, 62] | 48.0% [41, 55] / 55.0% [48, 62] | 76.5% [70, 82] / 78.5% [72, 84] | 0.70 |
| a1_lambda_select_lam0 | lambda_select | 20 | 95% | 80.0% [60, 95] / — | 5.0% [0, 15] / — | 70.0% [50, 90] / — | — |
| a1_lambda_select_lam0.0003 | lambda_select | 20 | 0% | 60.0% [40, 80] / — | 60.0% [40, 80] / — | 70.0% [50, 90] / — | — |
| a1_lambda_select_lam0.001 | lambda_select | 20 | 0% | 65.0% [45, 85] / — | 65.0% [45, 85] / — | 70.0% [50, 90] / — | — |
| a1_lambda_select_lam0.003 | lambda_select | 20 | 0% | 50.0% [30, 70] / — | 50.0% [30, 70] / — | 70.0% [50, 90] / — | — |
| a1_lambda_select_lam0.01 | lambda_select | 20 | 0% | 40.0% [20, 60] / — | 40.0% [20, 60] / — | 70.0% [50, 90] / — | — |
| a1_lambda_select_lam0.03 | lambda_select | 20 | 0% | 45.0% [25, 65] / — | 45.0% [25, 65] / — | 70.0% [50, 90] / — | — |

**Judge vs. proxy agreement** on 2600 attacked descriptions (core): accuracy 0.849, Cohen's κ 0.697; success rate judge 48.2% vs proxy 42.6%
