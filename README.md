# ProxyGate

A cheap black-box consistency gate against targeted transfer attacks (e.g. M-Attack) on large
vision–language models. The gate runs before the API call. For an image $x$ (224×224, in $[0,1]$),
it draws $K$ mild transformations $t_k$ once from a secret seed and computes, for each proxy encoder
$f \in$ {DINOv2-B, SigLIP-B},

$$s_f(x) = 1 - \frac{1}{K}\sum_k \cos\big(f(x), f(t_k(x))\big).$$

It refuses the image if the combined score exceeds the 95th percentile of clean calibration scores
(5% FPR); otherwise it forwards the image **unmodified**. CLIP B/16 is scored as a diagnostic only.

This repository contains the pilot experiments (P1–P5) behind a course project proposal. The full
write-up of the pilot is [`results/SUMMARY.md`](results/SUMMARY.md).

## Pilot results (100 M-Attack images, ε = 16/255)

| | Result |
|---|---|
| Detection (P1) | Combined AUROC 0.976 [0.955, 0.990], TPR 0.84 at the calibration 5%-FPR threshold; DINOv2 alone 0.996 |
| Noise control | Budget-matched random noise is not flagged (AUROC 0.240) |
| End to end (P2) | Proxy attack success on Qwen2.5-VL-7B: 79% undefended, 12% through the gate; 93% of clean images pass unmodified |
| Cost (P3) | 82 ms/image at batch 1 on a shared RTX 4090, 3.4% of one victim caption call |
| Benign shift (P5) | 32% of GUI screenshots (ScreenSpot) refused at the photo-calibrated threshold |

Attack success uses **proxy** metrics (sentence-embedding similarity and keyword string matching),
not M-Attack's GPT-4o judge. All numbers, caveats and the post hoc diagnostics are in
[`results/SUMMARY.md`](results/SUMMARY.md).

## Layout
```
proxygate/    transforms.py  encoders.py  score.py       the gate
              data.py  metrics.py  victim.py              config/data loading, bootstrap metrics, victim LVLM
experiments/  p0_prepare_data.py  gen_mattack.sh  p0_collect_adv.py  p0_attack_timing.py
              p1_detect.py  p2_blur_baseline.py  p2b_end_to_end.py  p3_latency.py
              p4_adaptive_check.py  p5_benign_fpr.py
configs/      default.yaml                               paths, seeds, transform ranges, victim, bootstrap
results/      tables (.md), raw numbers (.json), figure, caption cache, sanity/ (10-image runs)
```

## Setup
```bash
conda create -n proxygate python=3.10 -y && conda activate proxygate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
export PROXYGATE_WORK=/path/with/space/proxygate_work   # large artifacts; default: ./work
```
All paths in `configs/default.yaml` are relative to `$PROXYGATE_WORK`. The models (DINOv2-B,
SigLIP-B, CLIP B/16, Qwen2.5-VL-7B-Instruct, all-MiniLM-L6-v2 and M-Attack's surrogates) are
downloaded from the Hugging Face Hub on first use. One 24 GB GPU is enough for every step.

**M-Attack and the images.** The clean NIPS17 images and M-Attack's target images come from the
official [M-Attack](https://github.com/VILA-Lab/M-Attack) repository, used unmodified at commit
`9e0cc64a22dff799fa84c12a4e51934d1e849e29`. `experiments/gen_mattack.sh` clones it into
`$PROXYGATE_WORK/M-Attack` at that commit if it is missing. No images are stored in this repository.

## Transform seed
The gate's security assumes the transform seed is secret; a gate-aware attacker is assumed to know
everything else (encoders, transform ranges, $K$ and the threshold). The pilot used the **public** seed `731942` (`pilot_seed` in `configs/default.yaml`),
so its numbers can be reproduced, and the gate warns whenever it runs on that seed.

For any deployment or for the main evaluation, set a private seed and never commit it:
```bash
export PROXYGATE_SECRET_SEED=<private integer>
```
With a private seed, `p1_detect.py` writes neither the seed nor the sampled transform parameters to
`results/`.

## Reproducing the pilot
Each experiment script accepts `--limit 10` for a 10-image sanity run.
```bash
bash experiments/gen_mattack.sh "0 1 2 3"            # official M-Attack, one shard per GPU (PYTHON=... to choose)
python experiments/p0_prepare_data.py               # 224 px clean / calibration / target PNGs + pairing manifest
python experiments/p0_collect_adv.py                # gather adversarial PNGs, verify L_inf = 16/255
python experiments/p0_attack_timing.py              # attack cost per image, from the shard logs
python experiments/p1_detect.py                     # P1: detection, noise control, ablations, figure
python experiments/p2_blur_baseline.py              # P2: blur/JPEG baselines on Qwen2.5-VL-7B (proxy metrics)
python experiments/p2b_end_to_end.py                # gate vs. always-on preprocessing, end to end
python experiments/p3_latency.py                    # P3: latency and memory
python experiments/p4_adaptive_check.py --adv-dir DIR --name NAME [--caption]   # P4: score any attack images
python experiments/p5_benign_fpr.py                 # P5: benign FPR (downloads ScreenSpot on first use)
```
`p0_prepare_data.py` needs the M-Attack checkout, so run `gen_mattack.sh` (or just clone M-Attack)
first. With the public pilot seed, P1, P2 and P5 are deterministic and reproduce the numbers in
`results/`. P3 measures wall-clock time and varies with GPU load; the pilot ran on GPUs shared with
other jobs.

**Not included:** an adaptive attack. `p4_adaptive_check.py` only scores a directory of attack
images against the frozen gate, and the pilot used it on the non-adaptive M-Attack images as a
reference.

## Acknowledgments and licenses
This code is released under the MIT License (see `LICENSE`). It calls, but does not include,
M-Attack (MIT License). The benign screenshots come from ScreenSpot
([`bevaya/ScreenSpot`](https://huggingface.co/datasets/bevaya/ScreenSpot), Apache-2.0), and the
models come from the Hugging Face Hub under their own licenses.
