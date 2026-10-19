## P1 results (n_eval pairs = 10, n_calib = 10, K = 8, seed = 731942, bootstrap = 1000)

**Default transform family (no crop), K=8**

| Score | AUROC [95% CI] | TPR @ calib-5%FPR thr [95% CI] | realized FPR on eval clean [95% CI] | threshold |
|---|---|---|---|---|
| DINOv2-B | 1.000 [1.000, 1.000] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.60] | 0.0319 |
| SigLIP-B | 1.000 [1.000, 1.000] | 1.00 [1.00, 1.00] | 0.10 [0.00, 0.40] | 0.0886 |
| CLIP B/16 (diagnostic) | 0.830 [0.580, 1.000] | 0.30 [0.10, 0.80] | 0.00 [0.00, 0.30] | 0.0768 |
| ProxyGate = max(DINOv2, SigLIP) | 1.000 [1.000, 1.000] | 1.00 [1.00, 1.00] | 0.10 [0.00, 0.40] | 0.0886 |
| diagnostic: max of calib-standardized DINOv2/SigLIP | 1.000 [1.000, 1.000] | 1.00 [1.00, 1.00] | 0.10 [0.00, 0.60] | 2.0437 |

**Control (not an attack): clean + uniform random noise U[-16,16]/255 vs clean, K=8**

| Score | AUROC [95% CI] | TPR @ calib-5%FPR thr [95% CI] | realized FPR on eval clean [95% CI] | threshold |
|---|---|---|---|---|
| DINOv2-B | 0.310 [0.140, 0.420] | 0.00 [0.00, 0.40] | 0.00 [0.00, 0.60] | 0.0319 |
| SigLIP-B | 0.200 [0.000, 0.390] | 0.00 [0.00, 0.40] | 0.10 [0.00, 0.40] | 0.0886 |
| CLIP B/16 (diagnostic) | 0.450 [0.280, 0.600] | 0.00 [0.00, 0.20] | 0.00 [0.00, 0.30] | 0.0768 |
| ProxyGate = max(DINOv2, SigLIP) | 0.200 [0.000, 0.390] | 0.00 [0.00, 0.40] | 0.10 [0.00, 0.40] | 0.0886 |
| diagnostic: max of calib-standardized DINOv2/SigLIP | 0.300 [0.110, 0.420] | 0.00 [0.00, 0.40] | 0.10 [0.00, 0.60] | 2.0437 |

**Ablation: + RandomResizedCrop(scale=(0.5,1.0)) in the family, K=8**

| Score | AUROC [95% CI] | TPR @ calib-5%FPR thr [95% CI] | realized FPR on eval clean [95% CI] | threshold |
|---|---|---|---|---|
| DINOv2-B | 0.990 [0.960, 1.000] | 1.00 [1.00, 1.00] | 0.10 [0.00, 0.70] | 0.0288 |
| SigLIP-B | 1.000 [1.000, 1.000] | 1.00 [1.00, 1.00] | 0.10 [0.00, 0.40] | 0.0703 |
| CLIP B/16 (diagnostic) | 0.790 [0.540, 0.960] | 0.30 [0.00, 0.70] | 0.00 [0.00, 0.30] | 0.0669 |
| ProxyGate = max(DINOv2, SigLIP) | 1.000 [1.000, 1.000] | 1.00 [1.00, 1.00] | 0.20 [0.00, 0.60] | 0.0703 |
| diagnostic: max of calib-standardized DINOv2/SigLIP | 0.990 [0.960, 1.000] | 1.00 [1.00, 1.00] | 0.10 [0.00, 0.70] | 1.7704 |

**Ablation: K for the combined score (no crop)**

| K | AUROC [95% CI] | TPR @ calib-5%FPR thr [95% CI] | realized FPR on eval clean [95% CI] | threshold |
|---|---|---|---|---|
| 2 | 1.000 [1.000, 1.000] | 1.00 [1.00, 1.00] | 0.10 [0.00, 0.40] | 0.1340 |
| 4 | 1.000 [1.000, 1.000] | 1.00 [1.00, 1.00] | 0.10 [0.00, 0.40] | 0.1030 |
| 8 | 1.000 [1.000, 1.000] | 1.00 [1.00, 1.00] | 0.10 [0.00, 0.40] | 0.0886 |
| 16 | 1.000 [1.000, 1.000] | 1.00 [1.00, 1.00] | 0.10 [0.00, 0.50] | 0.0722 |

**Go/no-go:** combined AUROC = 1.000 → **GO**
**CLIP-only flag:** no (AUROC DINOv2 1.000, SigLIP 1.000, CLIP 0.830)

Transforms (K=8, default): blur(sigma=1.409); jpeg(quality=83); noise(std=0.024, noise_seed=35282857); resize(scale=0.720); jitter(brightness=0.998, contrast=0.915, saturation=0.977); blur(sigma=1.061); jpeg(quality=81); noise(std=0.028, noise_seed=1781671752)

Transforms (K=8, crop ablation): jpeg(quality=78); noise(std=0.010, noise_seed=404715393); blur(sigma=1.220); crop(top=0.045, left=0.034, height=0.896, width=0.865); resize(scale=0.696); jitter(brightness=1.012, contrast=0.910, saturation=1.027); blur(sigma=0.932); jpeg(quality=87)
