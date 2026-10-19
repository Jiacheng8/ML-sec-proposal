## P1 results (n_eval pairs = 100, n_calib = 100, K = 8, seed = 731942 (public pilot seed), bootstrap = 1000)

**Default transform family (no crop), K=8**

| Score | AUROC [95% CI] | TPR @ calib-5%FPR thr [95% CI] | realized FPR on eval clean [95% CI] | threshold |
|---|---|---|---|---|
| DINOv2-B | 0.996 [0.989, 1.000] | 0.96 [0.91, 1.00] | 0.02 [0.00, 0.09] | 0.0496 |
| SigLIP-B | 0.944 [0.910, 0.969] | 0.74 [0.59, 0.89] | 0.07 [0.02, 0.12] | 0.0972 |
| CLIP B/16 (diagnostic) | 0.836 [0.777, 0.889] | 0.49 [0.37, 0.66] | 0.06 [0.01, 0.16] | 0.0800 |
| ProxyGate = max(DINOv2, SigLIP) | 0.976 [0.955, 0.990] | 0.84 [0.71, 0.96] | 0.07 [0.02, 0.12] | 0.0972 |
| diagnostic: max of calib-standardized DINOv2/SigLIP | 0.993 [0.984, 0.999] | 0.96 [0.90, 1.00] | 0.05 [0.01, 0.10] | 2.2189 |

**Control (not an attack): clean + uniform random noise U[-16,16]/255 vs clean, K=8**

| Score | AUROC [95% CI] | TPR @ calib-5%FPR thr [95% CI] | realized FPR on eval clean [95% CI] | threshold |
|---|---|---|---|---|
| DINOv2-B | 0.283 [0.243, 0.315] | 0.00 [0.00, 0.00] | 0.02 [0.00, 0.09] | 0.0496 |
| SigLIP-B | 0.240 [0.200, 0.283] | 0.02 [0.00, 0.06] | 0.07 [0.02, 0.12] | 0.0972 |
| CLIP B/16 (diagnostic) | 0.453 [0.403, 0.499] | 0.05 [0.01, 0.11] | 0.06 [0.01, 0.16] | 0.0800 |
| ProxyGate = max(DINOv2, SigLIP) | 0.240 [0.200, 0.283] | 0.02 [0.00, 0.06] | 0.07 [0.02, 0.12] | 0.0972 |
| diagnostic: max of calib-standardized DINOv2/SigLIP | 0.244 [0.201, 0.287] | 0.02 [0.00, 0.05] | 0.05 [0.01, 0.10] | 2.2189 |

**Ablation: + RandomResizedCrop(scale=(0.5,1.0)) in the family, K=8**

| Score | AUROC [95% CI] | TPR @ calib-5%FPR thr [95% CI] | realized FPR on eval clean [95% CI] | threshold |
|---|---|---|---|---|
| DINOv2-B | 0.994 [0.985, 0.999] | 0.99 [0.90, 1.00] | 0.06 [0.01, 0.12] | 0.0418 |
| SigLIP-B | 0.941 [0.908, 0.969] | 0.82 [0.59, 0.91] | 0.08 [0.02, 0.15] | 0.0807 |
| CLIP B/16 (diagnostic) | 0.815 [0.755, 0.872] | 0.35 [0.25, 0.55] | 0.06 [0.02, 0.16] | 0.0701 |
| ProxyGate = max(DINOv2, SigLIP) | 0.972 [0.947, 0.990] | 0.91 [0.74, 0.98] | 0.08 [0.02, 0.15] | 0.0807 |
| diagnostic: max of calib-standardized DINOv2/SigLIP | 0.992 [0.981, 0.998] | 0.94 [0.88, 1.00] | 0.05 [0.02, 0.16] | 2.8247 |

**Ablation: K for the combined score (no crop)**

| K | AUROC [95% CI] | TPR @ calib-5%FPR thr [95% CI] | realized FPR on eval clean [95% CI] | threshold |
|---|---|---|---|---|
| 2 | 0.990 [0.977, 0.998] | 0.95 [0.83, 1.00] | 0.06 [0.00, 0.13] | 0.1444 |
| 4 | 0.980 [0.962, 0.992] | 0.87 [0.77, 0.98] | 0.07 [0.02, 0.13] | 0.1137 |
| 8 | 0.976 [0.955, 0.990] | 0.84 [0.71, 0.96] | 0.07 [0.02, 0.12] | 0.0972 |
| 16 | 0.976 [0.954, 0.991] | 0.86 [0.78, 0.96] | 0.05 [0.02, 0.12] | 0.0842 |

**Diagnostic (post hoc, eval set): single-transform AUROC of 1 - cos(f(x), f(t_k(x))), first 16 draws**

| k | transform | DINOv2 | SigLIP | CLIP |
|---|---|---|---|---|
| 0 | blur(sigma=1.409) | 0.992 | 0.969 | 0.950 |
| 1 | jpeg(quality=83) | 0.989 | 0.913 | 0.635 |
| 2 | noise(std=0.024, noise_seed=35282857) | 0.937 | 0.267 | 0.055 |
| 3 | resize(scale=0.720) | 0.995 | 0.875 | 0.809 |
| 4 | jitter(brightness=0.998, contrast=0.915, saturation=0.977) | 0.939 | 0.607 | 0.356 |
| 5 | blur(sigma=1.061) | 0.989 | 0.938 | 0.867 |
| 6 | jpeg(quality=81) | 0.988 | 0.920 | 0.711 |
| 7 | noise(std=0.028, noise_seed=1781671752) | 0.957 | 0.380 | 0.137 |
| 8 | jitter(brightness=0.913, contrast=0.953, saturation=1.025) | 0.952 | 0.619 | 0.405 |
| 9 | resize(scale=0.697) | 0.994 | 0.879 | 0.818 |
| 10 | noise(std=0.020, noise_seed=2085208998) | 0.857 | 0.161 | 0.010 |
| 11 | resize(scale=0.676) | 0.995 | 0.904 | 0.834 |
| 12 | jpeg(quality=70) | 0.994 | 0.919 | 0.786 |
| 13 | jitter(brightness=1.044, contrast=0.960, saturation=1.075) | 0.873 | 0.758 | 0.524 |
| 14 | blur(sigma=0.963) | 0.990 | 0.917 | 0.812 |
| 15 | jpeg(quality=88) | 0.994 | 0.893 | 0.649 |

**Go/no-go:** combined AUROC = 0.976 → **GO**
**CLIP-only flag:** no (AUROC DINOv2 0.996, SigLIP 0.944, CLIP 0.836)

Transforms (K=8, default): blur(sigma=1.409); jpeg(quality=83); noise(std=0.024, noise_seed=35282857); resize(scale=0.720); jitter(brightness=0.998, contrast=0.915, saturation=0.977); blur(sigma=1.061); jpeg(quality=81); noise(std=0.028, noise_seed=1781671752)

Transforms (K=8, crop ablation): jpeg(quality=78); noise(std=0.010, noise_seed=404715393); blur(sigma=1.220); crop(top=0.045, left=0.034, height=0.896, width=0.865); resize(scale=0.696); jitter(brightness=1.012, contrast=0.910, saturation=1.027); blur(sigma=0.932); jpeg(quality=87)
