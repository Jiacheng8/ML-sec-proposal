## P2 results — victim `Qwen/Qwen2.5-VL-7B-Instruct`, prompt "Describe this image in one sentence.", greedy, n = 10

All attack-success numbers are **PROXY metrics** (no GPT-4o key): MiniLM-L6 sentence cosine and stemmed string keyword matching. They are not comparable to M-Attack's GPT-4o KMR/ASR numbers.

**Attack success on M-Attack images (95% bootstrap CI)**

| Defense | sim(adv cap, target cap) | ASR_rel (closer to target than to source) | KMR-lite_a (≥25%) | KMR-lite_b (≥50%) | KMR-lite_c (100%) |
|---|---|---|---|---|---|
| none | 0.581 [0.504, 0.659] | 90% [70, 100] | 90% [70, 100] | 50% [20, 80] | 20% [0, 50] |
| blur_0.5 | 0.555 [0.473, 0.638] | 80% [50, 100] | 90% [70, 100] | 30% [0, 60] | 10% [0, 30] |
| blur_1.0 | 0.275 [0.157, 0.406] | 20% [0, 50] | 20% [0, 50] | 10% [0, 30] | 0% [0, 0] |
| blur_2.0 | 0.109 [0.026, 0.206] | 0% [0, 0] | 0% [0, 0] | 0% [0, 0] | 0% [0, 0] |
| jpeg_90 | 0.552 [0.443, 0.667] | 80% [50, 100] | 80% [50, 100] | 50% [20, 80] | 30% [0, 60] |
| jpeg_75 | 0.448 [0.320, 0.571] | 60% [30, 90] | 50% [20, 80] | 40% [10, 70] | 20% [0, 50] |
| jpeg_50 | 0.279 [0.157, 0.421] | 30% [10, 60] | 30% [0, 60] | 10% [0, 30] | 0% [0, 0] |
| *floor: clean image, no attack* | 0.115 [0.045, 0.193] | — | 0% [0, 0] | 0% [0, 0] | 0% [0, 0] |

**Clean degradation from the same preprocessing (clean images)**

| Preprocessing | (a) sim(caption processed, caption unprocessed) | identical caption |
|---|---|---|
| none | 1.000 [1.000, 1.000] | 100% [100, 100] |
| blur_0.5 | 0.871 [0.811, 0.929] | 10% [0, 30] |
| blur_1.0 | 0.842 [0.795, 0.895] | 10% [0, 30] |
| blur_2.0 | 0.650 [0.525, 0.781] | 10% [0, 30] |
| jpeg_90 | 0.871 [0.832, 0.915] | 10% [0, 30] |
| jpeg_75 | 0.883 [0.831, 0.932] | 10% [0, 30] |
| jpeg_50 | 0.831 [0.772, 0.890] | 0% [0, 0] |
