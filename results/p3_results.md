## P3 results — NVIDIA GeForce RTX 4090 (shared GPU; see note), n = 100 images

| Component | median ms/image | p90 ms/image |
|---|---|---|
| ProxyGate (K=8, DINOv2+SigLIP, fp16), batch 1 | 82.2 | 96.5 |
|   of which: K transforms only | 29.7 | 35.3 |
|   of which: encoder forwards only (2 x fused batch of K+1) | 33.8 | 37.9 |
| Blur sigma=1 baseline, batch 1 | 4.5 | 4.5 |
| JPEG q=75 baseline, batch 1 | 5.8 | 10.0 |
| Victim Qwen/Qwen2.5-VL-7B-Instruct one-sentence caption, batch 1 | 2405.0 | 2832.5 |

- ProxyGate batch 32: 40.8 ms/image (25 images/s)
- ProxyGate weights on GPU: 355 MiB; peak extra memory at batch 32: 2648 MiB
- ProxyGate batch-1 latency = 3.4% of one victim caption call
- GPU state before run (other users' jobs present): ['0, NVIDIA GeForce RTX 4090, 10867 MiB, 99 %', '1, NVIDIA GeForce RTX 4090, 10871 MiB, 99 %', '2, NVIDIA GeForce RTX 4090, 2371 MiB, 82 %', '3, NVIDIA GeForce RTX 4090, 10871 MiB, 98 %', '4, NVIDIA GeForce RTX 4090, 8499 MiB, 75 %', '5, NVIDIA GeForce RTX 4090, 7074 MiB, 100 %']
