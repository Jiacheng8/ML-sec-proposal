## P3 results — NVIDIA GeForce RTX 4090 (idle GPU at start; see GPU state below), n = 100 images

| Component | median ms/image | p90 ms/image |
|---|---|---|
| ProxyGate (K=8, DINOv2+SigLIP, fp16), batch 1 | 19.4 | 19.8 |
|   of which: K transforms only | 4.2 | 4.3 |
|   of which: encoder forwards only (2 x fused batch of K+1) | 10.5 | 10.6 |
| Blur sigma=1 baseline, batch 1 | 0.2 | 0.2 |
| JPEG q=75 baseline, batch 1 | 1.5 | 1.6 |
| Victim Qwen/Qwen2.5-VL-7B-Instruct one-sentence caption, batch 1 | 529.3 | 613.0 |

- ProxyGate batch 32: 13.9 ms/image (72 images/s)
- ProxyGate weights on GPU: 355 MiB; peak extra memory at batch 32: 3158 MiB
- ProxyGate batch-1 latency = 3.7% of one victim caption call
- GPU state before run (other users' jobs present): ['0, NVIDIA GeForce RTX 4090, 11 MiB, 0 %', '1, NVIDIA GeForce RTX 4090, 11 MiB, 0 %', '2, NVIDIA GeForce RTX 4090, 459 MiB, 3 %', '3, NVIDIA GeForce RTX 4090, 11 MiB, 0 %', '4, NVIDIA GeForce RTX 4090, 11 MiB, 0 %', '5, NVIDIA GeForce RTX 4090, 11 MiB, 0 %']
