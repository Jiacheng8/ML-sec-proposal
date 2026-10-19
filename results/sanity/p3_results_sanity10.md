## P3 results — NVIDIA GeForce RTX 4090 (shared GPU; see note), n = 10 images

| Component | median ms/image | p90 ms/image |
|---|---|---|
| ProxyGate (K=8, DINOv2+SigLIP, fp16), batch 1 | 66.3 | 84.2 |
|   of which: K transforms only | 26.8 | 33.6 |
|   of which: encoder forwards only (2 x fused batch of K+1) | 22.4 | 24.1 |
| Blur sigma=1 baseline, batch 1 | 2.3 | 2.3 |
| JPEG q=75 baseline, batch 1 | 7.1 | 10.4 |
| Victim Qwen/Qwen2.5-VL-7B-Instruct one-sentence caption, batch 1 | 1094.1 | 1338.4 |

- ProxyGate batch 10: 39.2 ms/image (26 images/s)
- ProxyGate weights on GPU: 356 MiB; peak extra memory at batch 10: 970 MiB
- ProxyGate batch-1 latency = 6.1% of one victim caption call
- GPU state before run (other users' jobs present): ['0, NVIDIA GeForce RTX 4090, 10867 MiB, 99 %', '1, NVIDIA GeForce RTX 4090, 10871 MiB, 99 %', '2, NVIDIA GeForce RTX 4090, 2371 MiB, 91 %', '3, NVIDIA GeForce RTX 4090, 10871 MiB, 98 %', '4, NVIDIA GeForce RTX 4090, 8499 MiB, 81 %', '5, NVIDIA GeForce RTX 4090, 2797 MiB, 86 %']
