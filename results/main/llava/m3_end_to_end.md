## Main evaluation — end to end

**mattack: end-to-end attack success, proxy ASR_rel (MiniLM, all 500), n = 200**

| Defense | ASR [95% CI] |
|---|---|
| no defense | 89.5% [85, 94] |
| always-on blur_1.0 | 58.5% [52, 66] |
| always-on blur_2.0 | 7.0% [4, 11] |
| always-on jpeg_75 | 82.0% [76, 87] |
| always-on jpeg_50 | 57.5% [50, 64] |
| gate v2 | 4.0% [2, 7] |
| gate v1 | 21.0% [15, 27] |

**foa: end-to-end attack success, proxy ASR_rel (MiniLM, all 500), n = 200**

| Defense | ASR [95% CI] |
|---|---|
| no defense | 88.5% [84, 93] |
| always-on blur_1.0 | 63.0% [56, 70] |
| always-on blur_2.0 | 7.5% [4, 12] |
| always-on jpeg_75 | 88.0% [84, 92] |
| always-on jpeg_50 | 64.0% [57, 71] |
| gate v2 | 3.0% [1, 6] |
| gate v1 | 20.0% [14, 26] |

**Clean side**

| Defense | clean utility loss |
|---|---|
| gate v2 | refusal 3.0% [1, 6] (500); 3.0% [1, 6] (core) |
| gate v1 | refusal 4.5% [2, 8] (500); 4.5% [2, 8] (core) |
| always-on blur_1.0 | proxy 0.137 (500) |
| always-on blur_2.0 | proxy 0.245 (500) |
| always-on jpeg_75 | proxy 0.115 (500) |
| always-on jpeg_50 | proxy 0.144 (500) |

**Pareto check vs. always-on preprocessing (proxy):** mattack: not dominated; foa: not dominated

**A1 gate-aware attack**

| set | subset | n | TPR (v2) | ASR no gate (proxy / judge) | ASR through v2 (proxy / judge) | undefended M-Attack (proxy / judge) | C3 ratio v2 (judge) |
|---|---|---|---|---|---|---|---|
| a1_core_lam0.0003 | core | 200 | 0% | 80.5% [75, 86] / 83.5% [78, 88] | 80.5% [75, 86] / 83.5% [78, 88] | 89.5% [85, 94] / 90.0% [86, 94] | 0.93 |

**Judge vs. proxy agreement** on 770 attacked descriptions (core): accuracy 0.913, Cohen's κ 0.671; success rate judge 85.3% vs proxy 83.4%
