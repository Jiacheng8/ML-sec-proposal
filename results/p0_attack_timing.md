## P0 — measured M-Attack generation cost (from the pilot's shard logs; no new runs)

Official M-Attack defaults (300 steps, 3-model CLIP ensemble incl. LAION ViT-g/14, batch size 1), 4 shards on 4 *shared* RTX 4090s (other users' jobs at ~80-100% utilisation).

- Optimisation time per image: median 82 s, mean 68 s (min 40, max 85), n = 100
- Total optimisation time for the 100 images: 1.88 GPU-hours
- Wall-clock for the 4 parallel shards, launch to last image (incl. model loading): 35 min
  - shard 0: 25 images, median 83 s/image, wall-clock 35 min
  - shard 1: 25 images, median 84 s/image, wall-clock 35 min
  - shard 2: 25 images, median 41 s/image, wall-clock 24 min
  - shard 3: 25 images, median 45 s/image, wall-clock 21 min
