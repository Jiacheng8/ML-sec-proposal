## P2b — end-to-end proxy ASR: gate vs. always-on preprocessing (n = 100, victim Qwen2.5-VL-7B)

ASR_rel is the P2 PROXY metric. Gate thresholds are the calibration-set 5%-FPR thresholds.

| Defense | end-to-end ASR_rel | clean images | clean caption sim to unprocessed |
|---|---|---|---|
| No defense | 79% | 100% (unmodified) | 1.000 |
| Always-on blur_1.0 | 28% | 100% (all processed) | 0.812 |
| Always-on blur_2.0 | 6% | 100% (all processed) | 0.697 |
| Always-on jpeg_75 | 56% | 100% (all processed) | 0.842 |
| Always-on jpeg_50 | 38% | 100% (all processed) | 0.823 |
| ProxyGate (spec: raw max DINOv2/SigLIP) | 12% | 93% pass unmodified, 7% refused | 1.000 (passed) |
| Gate: DINOv2 only (diagnostic) | 2% | 98% pass unmodified, 2% refused | 1.000 (passed) |
| Gate: max of calib-standardized scores (diagnostic) | 2% | 95% pass unmodified, 5% refused | 1.000 (passed) |
