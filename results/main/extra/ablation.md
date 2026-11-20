## Additional, post hoc ablations on the fresh split (not pre-registered)

AUROC and TPR at the calibration 5%-FPR threshold; 500 clean vs. 500 attacked photos; private seed.

**Number of transformations K (v2 family, std. max of DINOv2/SigLIP)**

| Variant | mattack AUROC | mattack TPR | foa AUROC | foa TPR |
|---|---|---|---|---|
| 1 | 0.965 [0.954, 0.975] | 0.85 | 0.963 [0.952, 0.974] | 0.85 |
| 2 | 0.993 [0.989, 0.997] | 0.96 | 0.995 [0.991, 0.997] | 0.98 |
| 4 | 0.994 [0.990, 0.997] | 0.96 | 0.994 [0.990, 0.997] | 0.97 |
| 8 | 0.994 [0.990, 0.997] | 0.96 | 0.995 [0.991, 0.997] | 0.97 |
| 16 | 0.994 [0.990, 0.997] | 0.97 | 0.995 [0.992, 0.998] | 0.98 |

**Transformation type (K = 8, std. max of DINOv2/SigLIP)**

| Variant | mattack AUROC | mattack TPR | foa AUROC | foa TPR |
|---|---|---|---|---|
| blur only | 0.990 [0.986, 0.994] | 0.95 | 0.989 [0.985, 0.993] | 0.94 |
| resize only | 0.993 [0.989, 0.996] | 0.96 | 0.994 [0.991, 0.997] | 0.96 |
| jpeg only | 0.986 [0.979, 0.992] | 0.95 | 0.986 [0.979, 0.992] | 0.96 |
| blur + resize + JPEG (v2) | 0.994 [0.990, 0.997] | 0.96 | 0.995 [0.991, 0.997] | 0.97 |

**Encoders (v2 family, K = 8)**

| Variant | mattack AUROC | mattack TPR | foa AUROC | foa TPR |
|---|---|---|---|---|
| DINOv2 | 0.995 [0.993, 0.998] | 0.98 | 0.996 [0.994, 0.998] | 0.98 |
| SigLIP | 0.973 [0.964, 0.980] | 0.82 | 0.972 [0.963, 0.980] | 0.84 |
| CLIP B/16 (attack surrogate) | 0.967 [0.957, 0.975] | 0.83 | 0.966 [0.956, 0.975] | 0.84 |
| raw max(DINOv2, SigLIP) | 0.985 [0.979, 0.991] | 0.91 | 0.986 [0.980, 0.990] | 0.91 |
| std. max(DINOv2, SigLIP) (v2) | 0.994 [0.990, 0.997] | 0.96 | 0.995 [0.991, 0.997] | 0.97 |
| std. max(DINOv2, SigLIP, CLIP) | 0.994 [0.991, 0.997] | 0.97 | 0.994 [0.991, 0.997] | 0.98 |

