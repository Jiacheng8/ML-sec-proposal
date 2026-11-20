## Additional (not pre-registered): GUI screenshots and per-domain calibration (gate v2)

100 calibration and 100 test screenshots from ScreenSpot (not used in the pilot); M-Attack (eps 16/255, L_inf 16/255) on 50 of the test screenshots. AUROC attacked vs. clean screenshots: 0.823 [0.742, 0.895].

| Threshold | FPR, test screenshots | TPR, attacked screenshots | FPR, clean photos | FPR desktop / mobile / web |
|---|---|---|---|---|
| photo-calibrated | 42% [33, 52] | 92% [84, 98] | 4% [2, 6] | 21% / 14% / 78% (n = 24 / 35 / 41) |
| screenshot-calibrated | 7% [3, 13] | 42% [28, 56] | 0% [0, 0] | 4% / 0% / 15% (n = 24 / 35 / 41) |
