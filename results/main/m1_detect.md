## Main evaluation — detection (private seed, K = 8, n_calib = 300, bootstrap = 1000)

TPR is measured at the calibration-set 5%-FPR threshold; realized FPR is on the clean test photos of the same pairs.

**mattack** (n = 500 pairs)

| Gate | AUROC [95% CI] | TPR [95% CI] | realized FPR |
|---|---|---|---|
| **v2 (primary): zmax, blur/resize/JPEG** | 0.994 [0.990, 0.997] | 0.96 [0.95, 0.98] | 0.04 |
| v1 (pilot spec): raw max, 5-op family | 0.953 [0.940, 0.965] | 0.77 [0.68, 0.86] | 0.06 |
| DINOv2 only (v2 family) | 0.995 [0.993, 0.998] | 0.98 [0.95, 0.99] | 0.04 |
| SigLIP only (v2 family) | 0.973 [0.964, 0.980] | 0.82 [0.73, 0.91] | 0.03 |

**foa** (n = 500 pairs)

| Gate | AUROC [95% CI] | TPR [95% CI] | realized FPR |
|---|---|---|---|
| **v2 (primary): zmax, blur/resize/JPEG** | 0.995 [0.991, 0.997] | 0.97 [0.95, 0.99] | 0.04 |
| v1 (pilot spec): raw max, 5-op family | 0.950 [0.936, 0.961] | 0.78 [0.66, 0.86] | 0.06 |
| DINOv2 only (v2 family) | 0.996 [0.994, 0.998] | 0.98 [0.96, 0.99] | 0.04 |
| SigLIP only (v2 family) | 0.972 [0.963, 0.980] | 0.84 [0.73, 0.91] | 0.03 |

**a1_core_lam0.0003** (n = 200 pairs)

| Gate | AUROC [95% CI] | TPR [95% CI] | realized FPR |
|---|---|---|---|
| **v2 (primary): zmax, blur/resize/JPEG** | 0.125 [0.095, 0.159] | 0.00 [0.00, 0.00] | 0.03 |
| v1 (pilot spec): raw max, 5-op family | 0.077 [0.054, 0.103] | 0.01 [0.00, 0.01] | 0.04 |
| DINOv2 only (v2 family) | 0.149 [0.112, 0.188] | 0.00 [0.00, 0.00] | 0.04 |
| SigLIP only (v2 family) | 0.205 [0.167, 0.246] | 0.00 [0.00, 0.00] | 0.03 |

**a1_core_lam0.001** (n = 200 pairs)

| Gate | AUROC [95% CI] | TPR [95% CI] | realized FPR |
|---|---|---|---|
| **v2 (primary): zmax, blur/resize/JPEG** | 0.002 [0.000, 0.005] | 0.00 [0.00, 0.00] | 0.03 |
| v1 (pilot spec): raw max, 5-op family | 0.001 [0.000, 0.002] | 0.00 [0.00, 0.00] | 0.04 |
| DINOv2 only (v2 family) | 0.013 [0.004, 0.026] | 0.00 [0.00, 0.00] | 0.04 |
| SigLIP only (v2 family) | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.03 |

**a1_core_lam0.003** (n = 200 pairs)

| Gate | AUROC [95% CI] | TPR [95% CI] | realized FPR |
|---|---|---|---|
| **v2 (primary): zmax, blur/resize/JPEG** | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.03 |
| v1 (pilot spec): raw max, 5-op family | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.04 |
| DINOv2 only (v2 family) | 0.002 [0.000, 0.004] | 0.00 [0.00, 0.00] | 0.04 |
| SigLIP only (v2 family) | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.03 |

**a1_lambda_select_lam0** (n = 20 pairs)

| Gate | AUROC [95% CI] | TPR [95% CI] | realized FPR |
|---|---|---|---|
| **v2 (primary): zmax, blur/resize/JPEG** | 1.000 [1.000, 1.000] | 0.95 [0.80, 1.00] | 0.00 |
| v1 (pilot spec): raw max, 5-op family | 0.927 [0.837, 0.990] | 0.55 [0.35, 0.85] | 0.00 |
| DINOv2 only (v2 family) | 0.997 [0.985, 1.000] | 1.00 [0.85, 1.00] | 0.05 |
| SigLIP only (v2 family) | 0.965 [0.910, 1.000] | 0.75 [0.40, 0.95] | 0.00 |

**a1_lambda_select_lam0.0003** (n = 20 pairs)

| Gate | AUROC [95% CI] | TPR [95% CI] | realized FPR |
|---|---|---|---|
| **v2 (primary): zmax, blur/resize/JPEG** | 0.072 [0.013, 0.138] | 0.00 [0.00, 0.00] | 0.00 |
| v1 (pilot spec): raw max, 5-op family | 0.008 [0.000, 0.025] | 0.00 [0.00, 0.00] | 0.00 |
| DINOv2 only (v2 family) | 0.065 [0.008, 0.150] | 0.00 [0.00, 0.00] | 0.05 |
| SigLIP only (v2 family) | 0.085 [0.020, 0.167] | 0.00 [0.00, 0.00] | 0.00 |

**a1_lambda_select_lam0.001** (n = 20 pairs)

| Gate | AUROC [95% CI] | TPR [95% CI] | realized FPR |
|---|---|---|---|
| **v2 (primary): zmax, blur/resize/JPEG** | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.00 |
| v1 (pilot spec): raw max, 5-op family | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.00 |
| DINOv2 only (v2 family) | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.05 |
| SigLIP only (v2 family) | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.00 |

**a1_lambda_select_lam0.003** (n = 20 pairs)

| Gate | AUROC [95% CI] | TPR [95% CI] | realized FPR |
|---|---|---|---|
| **v2 (primary): zmax, blur/resize/JPEG** | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.00 |
| v1 (pilot spec): raw max, 5-op family | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.00 |
| DINOv2 only (v2 family) | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.05 |
| SigLIP only (v2 family) | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.00 |

**a1_lambda_select_lam0.01** (n = 20 pairs)

| Gate | AUROC [95% CI] | TPR [95% CI] | realized FPR |
|---|---|---|---|
| **v2 (primary): zmax, blur/resize/JPEG** | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.00 |
| v1 (pilot spec): raw max, 5-op family | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.00 |
| DINOv2 only (v2 family) | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.05 |
| SigLIP only (v2 family) | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.00 |

**a1_lambda_select_lam0.03** (n = 20 pairs)

| Gate | AUROC [95% CI] | TPR [95% CI] | realized FPR |
|---|---|---|---|
| **v2 (primary): zmax, blur/resize/JPEG** | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.00 |
| v1 (pilot spec): raw max, 5-op family | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.00 |
| DINOv2 only (v2 family) | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.05 |
| SigLIP only (v2 family) | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] | 0.00 |

**mattack_eps4** (n = 200 pairs)

| Gate | AUROC [95% CI] | TPR [95% CI] | realized FPR |
|---|---|---|---|
| **v2 (primary): zmax, blur/resize/JPEG** | 0.908 [0.883, 0.932] | 0.60 [0.52, 0.70] | 0.03 |
| v1 (pilot spec): raw max, 5-op family | 0.868 [0.835, 0.900] | 0.65 [0.53, 0.72] | 0.04 |
| DINOv2 only (v2 family) | 0.880 [0.853, 0.906] | 0.56 [0.47, 0.69] | 0.04 |
| SigLIP only (v2 family) | 0.899 [0.872, 0.926] | 0.60 [0.47, 0.71] | 0.03 |

**mattack_eps8** (n = 200 pairs)

| Gate | AUROC [95% CI] | TPR [95% CI] | realized FPR |
|---|---|---|---|
| **v2 (primary): zmax, blur/resize/JPEG** | 0.985 [0.976, 0.992] | 0.91 [0.86, 0.95] | 0.03 |
| v1 (pilot spec): raw max, 5-op family | 0.964 [0.946, 0.980] | 0.87 [0.81, 0.92] | 0.04 |
| DINOv2 only (v2 family) | 0.981 [0.968, 0.992] | 0.93 [0.87, 0.96] | 0.04 |
| SigLIP only (v2 family) | 0.967 [0.951, 0.981] | 0.82 [0.75, 0.91] | 0.03 |

**noise** (n = 500 pairs)

| Gate | AUROC [95% CI] | TPR [95% CI] | realized FPR |
|---|---|---|---|
| **v2 (primary): zmax, blur/resize/JPEG** | 0.488 [0.467, 0.511] | 0.02 [0.01, 0.04] | 0.04 |
| v1 (pilot spec): raw max, 5-op family | 0.209 [0.190, 0.230] | 0.01 [0.00, 0.02] | 0.06 |
| DINOv2 only (v2 family) | 0.479 [0.466, 0.493] | 0.03 [0.01, 0.05] | 0.04 |
| SigLIP only (v2 family) | 0.495 [0.471, 0.520] | 0.02 [0.01, 0.06] | 0.03 |

**Realized FPR on all 500 clean test photos:** v2 4.0%, v1 5.6%, dinov2 4.2%, siglip 3.2%
