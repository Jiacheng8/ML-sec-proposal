## P2 results — victim `Qwen/Qwen2.5-VL-7B-Instruct`, prompt "Describe this image in one sentence.", greedy, n = 100

All attack-success numbers are **PROXY metrics** (no GPT-4o key): MiniLM-L6 sentence cosine and stemmed string keyword matching. They are not comparable to M-Attack's GPT-4o KMR/ASR numbers.

**Attack success on M-Attack images (95% bootstrap CI)**

| Defense | sim(adv cap, target cap) | ASR_rel (closer to target than to source) | KMR-lite_a (≥25%) | KMR-lite_b (≥50%) | KMR-lite_c (100%) |
|---|---|---|---|---|---|
| none | 0.571 [0.534, 0.605] | 79% [71, 87] | 74% [65, 83] | 51% [41, 61] | 16% [9, 24] |
| blur_0.5 | 0.567 [0.530, 0.602] | 80% [71, 87] | 74% [65, 82] | 51% [42, 61] | 17% [10, 25] |
| blur_1.0 | 0.314 [0.278, 0.352] | 28% [19, 37] | 27% [18, 36] | 17% [10, 25] | 3% [0, 7] |
| blur_2.0 | 0.178 [0.151, 0.205] | 6% [2, 11] | 5% [1, 10] | 4% [1, 8] | 1% [0, 3] |
| jpeg_90 | 0.548 [0.516, 0.580] | 82% [74, 89] | 75% [66, 82] | 53% [44, 62] | 12% [6, 18] |
| jpeg_75 | 0.436 [0.399, 0.473] | 56% [46, 66] | 55% [45, 65] | 32% [23, 41] | 8% [3, 13] |
| jpeg_50 | 0.357 [0.321, 0.395] | 38% [28, 48] | 44% [35, 54] | 26% [18, 35] | 1% [0, 3] |
| *floor: clean image, no attack* | 0.137 [0.119, 0.156] | — | 6% [2, 11] | 2% [0, 5] | 0% [0, 0] |

**Clean degradation from the same preprocessing (clean images)**

| Preprocessing | (a) sim(caption processed, caption unprocessed) | identical caption |
|---|---|---|
| none | 1.000 [1.000, 1.000] | 100% [100, 100] |
| blur_0.5 | 0.890 [0.869, 0.908] | 15% [8, 22] |
| blur_1.0 | 0.812 [0.783, 0.837] | 4% [1, 8] |
| blur_2.0 | 0.697 [0.661, 0.730] | 1% [0, 3] |
| jpeg_90 | 0.867 [0.847, 0.887] | 11% [5, 17] |
| jpeg_75 | 0.842 [0.822, 0.862] | 6% [2, 11] |
| jpeg_50 | 0.823 [0.796, 0.849] | 4% [1, 8] |
