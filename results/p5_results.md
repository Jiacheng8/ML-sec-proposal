## P5 results — benign FPR at the NIPS17-calibrated 5%-FPR threshold (0.0972), K=8

| Benign set | n | ProxyGate FPR [95% CI] | DINOv2-only FPR | SigLIP-only FPR | mean score | median score |
|---|---|---|---|---|---|---|
| nips17_clean (reference) | 100 | 7% [3, 12] | 2% | 7% | 0.0673 | 0.0667 |
| screenshots | 100 | 32% [23, 41] | 47% | 30% | 0.0876 | 0.0837 |
| coco_photos | 100 | 0% [0, 0] | 3% | 0% | 0.0594 | 0.0580 |
| nips17_jpeg75 | 100 | 4% [1, 8] | 0% | 4% | 0.0612 | 0.0575 |

Screenshots by platform: ios 23% (n=26), macos 41% (n=37), windows 30% (n=37)

Screenshots source: ScreenSpot (bevaya/ScreenSpot) test shard 0, first unique files per platform, resize-224 + center-crop
