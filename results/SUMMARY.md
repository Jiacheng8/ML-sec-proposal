# ProxyGate pilot — results summary

Run 2026-10-13. 100 clean NIPS17 images paired with 100 M-Attack (ε = 16/255) adversarial images; 100 separate NIPS17 images for calibration. All numbers below come from the files in this folder. Nothing was estimated or filled in by hand. Brackets are 95% bootstrap CIs (1000 resamples).

## Verdicts

| | Result |
|---|---|
| **P1 go/no-go** | **GO.** Combined ProxyGate AUROC **0.976** [0.955, 0.990]. TPR **0.84** [0.71, 0.96] at the calibration 5%-FPR threshold. |
| CLIP-only flag | **No.** CLIP is the *weakest* encoder (0.836); DINOv2 is strongest (0.996), then SigLIP (0.944). |
| Is it just detecting noise? | **No.** Budget-matched random noise (U[−16,16]/255) is not flagged: AUROC 0.240, TPR 0.02. |
| **P2 baseline** | M-Attack transfers to Qwen2.5-VL-7B: proxy ASR **79%**. Blur σ=1 → 28% and σ=2 → 6%, but every clean image gets degraded. JPEG is weaker. |
| End to end | With ProxyGate in front, proxy ASR is **12%** and 93% of clean images pass **unmodified**. |
| **P3 cost** | 66–82 ms/image at batch 1 on a *shared* RTX 4090 = **3–6%** of one Qwen caption call; 355 MiB of weights. |
| **P4** | **Skipped.** No adaptive attack was provided. The checker script is ready, and a non-adaptive reference is recorded. |
| **P5 benign FPR** | **Main risk.** **32%** [23, 41] of real GUI screenshots are rejected at the threshold calibrated on photos. |

**Three things to change in the proposal:**
1. **Change how the two encoder scores are combined.** The specified `max(s_DINOv2, s_SigLIP)` on raw scores is effectively SigLIP-only: SigLIP's raw score is the larger one on 100% of clean images and 99% of calibration images. That discards DINOv2, the best detector. Two diagnostic alternatives each reach AUROC ≈ 0.99 and TPR 0.96: standardizing each score by calibration mean/std before the max, or using DINOv2 alone.
2. **Drop additive noise and color jitter from the transform family.** Blur, resize and JPEG carry the signal. Noise is *inverted* for SigLIP and CLIP.
3. **Calibrate thresholds per input domain**, or route screenshot-like inputs to the cascade fallback.

Items 1 and 2 were chosen *after* seeing eval-set results, so they are optimistic and need confirming on a fresh split.

---

## Read first: deviations, gaps and caveats

1. **The task text I received was cut off** mid-P2 (at "…report (a) sentence similarity between captions of the processed and the"). I never saw item (b) of P2's clean-degradation metric, or the specs for P3, P4 and P5. I designed those from their titles and the CONFIG lines; each design is described in its section below. Please check them against your full spec.
2. **The CONFIG block was not filled in.** I used the values in the next section, discovered from the machine.
3. **There is no GPT-4o key**, so P2 uses only **proxy** metrics, labeled as such everywhere. They are *not* comparable to M-Attack's published KMR/ASR numbers.
4. **The GPUs were shared** with another user's jobs running at about 80–100% utilization the whole time. P3 latencies are inflated and noisy: the victim's caption call took 1.1 s in one run and 2.4 s in another.
5. **Attack generation was split into 4 parallel shards.** The M-Attack code and attack settings were unchanged. Each shard reseeds itself, so the random crop sequences differ from those of a single sequential run.
6. **Realized FPR on the held-out clean images is 7%, against a nominal 5%.** This is expected quantile noise with 100 calibration images.
7. **Sanity runs:** every experiment script was run on 10 images before its full run, with one exception: P4's 10-image sanity run happened *after* its full run. P1 and P2 were also smoke-tested with clean images standing in for adversarial ones, before the attack finished. Sanity outputs are in `results/sanity/`.

## Configuration as resolved

| CONFIG item | Value used |
|---|---|
| GPU | 6× RTX 4090 24 GB, shared. The attack ran on GPUs 0, 1, 3, 4; the experiments ran on GPUs 2 and 5. |
| NIPS17 image dir | The images bundled with M-Attack (already 224×224). **Eval:** `resources/images/bigscale/nips17` (M-Attack's own 100 attack sources). **Calibration:** the first 100 (numeric order) of the other 900 images in `bigscale_1000/nips17`, verified disjoint from eval by pixel hash. |
| M-Attack repo | Commit `9e0cc64a22dff799fa84c12a4e51934d1e849e29`, unmodified. Default `ensemble_3models.yaml`: ε=16, α=1, 300 steps, FGSM, surrogates CLIP B/16 + B/32 + LAION ViT-g/14, source and target crops. The exact commands are in [mattack_generation.txt](mattack_generation.txt). |
| Pre-generated adversarial images | None. I generated them fresh. (The official set `MBZUAI-LLM/M-Attack_AdvSamples` exists on the HF Hub but was not used.) Verified: L∞ = 16/255 on all 100 images; mean \|δ\| = 7.94/255. |
| OpenAI key | No, so P2 uses proxy metrics. |
| Adaptive attack (P4) | None, so P4 was skipped. |
| Benign screenshots (P5) | None given. I used 100 screenshots from the public ScreenSpot benchmark (26 iOS, 37 macOS, 37 Windows). |
| Transform seed | `731942`, the public pilot seed (`pilot_seed` in `configs/default.yaml`); a deployment or the main evaluation sets a private seed via `$PROXYGATE_SECRET_SEED` |
| Software | Python 3.10, torch 2.5.1+cu121, transformers 4.51.3, sentence-transformers 3.4.1; all encoders in fp16 |

---

## P1 — Does the detection signal exist?

Default transform family, K = 8 (two blurs, two JPEGs, two noises, one resize, one jitter). Thresholds are the 95th percentile of each score on the calibration set. Source: [p1_results.md](p1_results.md).

| Score | AUROC | TPR @ calib 5%-FPR thr | Realized FPR (eval clean) |
|---|---|---|---|
| DINOv2-B | **0.996** [0.989, 1.000] | **0.96** [0.91, 1.00] | 0.02 |
| SigLIP-B | 0.944 [0.910, 0.969] | 0.74 [0.59, 0.89] | 0.07 |
| CLIP B/16 (diagnostic) | 0.836 [0.777, 0.889] | 0.49 [0.37, 0.66] | 0.06 |
| **ProxyGate = max(DINOv2, SigLIP)** | **0.976** [0.955, 0.990] | **0.84** [0.71, 0.96] | 0.07 |
| *Diagnostic: max of calibration-standardized scores* | 0.993 [0.984, 0.999] | 0.96 [0.90, 1.00] | 0.05 |

![P1 score distributions](p1_hist.png)

**Control: random noise.** Clean images plus uniform noise U[−16,16]/255 (same L∞ and mean |δ| as the attack) score *lower* than clean images. Combined AUROC is 0.240 and TPR 0.02. So the gate responds to the structure of the adversarial perturbation, not to its energy.

**Ablation: adding RandomResizedCrop(0.5–1.0) to the family (K = 8).** Combined AUROC is 0.972 [0.947, 0.990] and TPR 0.91 [0.74, 0.98]. AUROC is unchanged within the CIs; the TPR gain is also within them.

**Ablation: K for the combined score.**

| K | AUROC | TPR |
|---|---|---|
| 2 | 0.990 [0.977, 0.998] | 0.95 [0.83, 1.00] |
| 4 | 0.980 [0.962, 0.992] | 0.87 [0.77, 0.98] |
| 8 | 0.976 [0.955, 0.990] | 0.84 [0.71, 0.96] |
| 16 | 0.976 [0.954, 0.991] | 0.86 [0.78, 0.96] |

More transforms do not help. The diagnostic below shows why: K=2 is {blur, JPEG}, and later draws add weak or inverted transform types.

**Diagnostic, chosen post hoc on the eval set: AUROC of each single transform**, ranges over the 16 draws.

| Transform type (draws) | DINOv2 | SigLIP | CLIP |
|---|---|---|---|
| blur (3) | 0.989–0.992 | 0.917–0.969 | 0.812–0.950 |
| down-up resize (3) | 0.994–0.995 | 0.875–0.904 | 0.809–0.834 |
| JPEG (4) | 0.988–0.994 | 0.893–0.920 | 0.635–0.786 |
| color jitter (3) | 0.873–0.952 | 0.607–0.758 | 0.356–0.524 |
| additive noise (3) | 0.857–0.957 | **0.161–0.380** | **0.010–0.137** |

AUROC below 0.5 means adversarial images are *more* stable than clean images under that transform.

## P2 — How strong is the zero-cost blur/JPEG baseline?

Victim: **Qwen2.5-VL-7B-Instruct** (it fit, so the LLaVA fallback was not needed). Prompt "Describe this image in one sentence.", greedy decoding.

**All success metrics are proxies**, because no GPT-4o key was available:
- **sim:** MiniLM-L6 cosine between the caption of the adversarial image and the caption of the unprocessed target image.
- **ASR_rel:** the adversarial image's caption is closer to the target's caption than to the caption of the identically processed clean source image.
- **KMR-lite:** stemmed exact-string match against the target's labelled keywords. It matches no synonyms, so it is stricter than M-Attack's GPT-4o keyword matching.

Source: [p2_results.md](p2_results.md); all 1,500 captions are in [p2_captions.json](p2_captions.json).

| Defense | sim to target | ASR_rel | KMR-lite_a (≥25%) | KMR-lite_b (≥50%) | KMR-lite_c (100%) |
|---|---|---|---|---|---|
| none | 0.571 | **79%** [71, 87] | 74% | 51% | 16% |
| blur σ=0.5 | 0.567 | 80% [71, 87] | 74% | 51% | 17% |
| blur σ=1 | 0.314 | **28%** [19, 37] | 27% | 17% | 3% |
| blur σ=2 | 0.178 | **6%** [2, 11] | 5% | 4% | 1% |
| JPEG 90 | 0.548 | 82% [74, 89] | 75% | 53% | 12% |
| JPEG 75 | 0.436 | 56% [46, 66] | 55% | 32% | 8% |
| JPEG 50 | 0.357 | 38% [28, 48] | 44% | 26% | 1% |
| *floor: clean image, no attack* | 0.137 | — | 6% | 2% | 0% |

**Clean degradation**: the same preprocessing applied to the clean images.

| Preprocessing | (a) caption sim to unprocessed | Identical caption |
|---|---|---|
| blur σ=0.5 / 1 / 2 | 0.890 / 0.812 / 0.697 | 15% / 4% / 1% |
| JPEG 90 / 75 / 50 | 0.867 / 0.842 / 0.823 | 11% / 6% / 4% |

Even the mildest settings (blur σ=0.5, JPEG 90), which do nothing to the attack, change Qwen's greedy caption wording on 85–89% of images. Their similarity of about 0.87–0.89 therefore mostly reflects rewording. Against that floor, blur σ=1 (0.81) is a modest real loss and σ=2 (0.70) a large one. The missing item (b) of this metric was not implemented because its definition was cut off.

**End to end: gate vs. always-on preprocessing.** This combines P1 scores with P2 captions. Source: [p2b_end_to_end.md](p2b_end_to_end.md).

| Defense | End-to-end proxy ASR_rel | What happens to clean images |
|---|---|---|
| No defense | 79% | unmodified |
| Always-on blur σ=1 / σ=2 | 28% / 6% | all blurred (caption sim 0.81 / 0.70) |
| Always-on JPEG 75 / 50 | 56% / 38% | all re-encoded (caption sim 0.84 / 0.82) |
| **ProxyGate (as specified)** | **12%** | 93% pass unmodified, 7% refused |
| *Gate on DINOv2 only (diagnostic)* | 2% | 98% pass, 2% refused |
| *Gate on standardized max (diagnostic)* | 2% | 95% pass, 5% refused |

The specified gate let 16 of the 100 adversarial images through, and 12 of those 16 still succeeded. So the images that evade the gate are mostly *working* attacks, not failed ones.

## P3 — Latency

My design (spec text not visible): CUDA-synchronized wall-clock time per image over 100 clean images. Encoders run in fp16; each encoder does one fused forward over x and all K = 8 transformed copies. Source: [p3_results.md](p3_results.md).

| Component | Median ms/image (p90) |
|---|---|
| ProxyGate, K=8, batch 1 | **82.2** (96.5). An earlier 10-image sanity run gave 66.3. |
| of which: the 8 transforms (JPEG round-trips run on CPU) | 29.7 |
| of which: encoder forwards (2 × 9 images) | 33.8 |
| Blur σ=1 / JPEG q75 alone | 4.5 / 5.8 |
| Victim: one Qwen2.5-VL-7B caption | **2405** (2833). The sanity run gave 1094. |

- **Overhead:** ProxyGate costs **3.4%** of one victim caption call in the full run and 6.1% in the sanity run.
- **Batching:** at batch 32 ProxyGate takes 40.8 ms/image (25 images/s). Batching barely helps, because the per-image CPU JPEG step and GPU contention dominate.
- **Memory:** 355 MiB of weights; peak 2,648 MiB (≈2.6 GiB) at batch 32, *including* those weights (the P3 script measures peak allocation relative to before the encoders are loaded).
- **Caveat:** all of this ran on shared GPUs, so treat these as upper bounds. On an idle GPU the ratio should be similar, but re-measure there for the proposal.

## P4 — Adaptive attack check: SKIPPED

No adaptive attack implementation was provided, and the P4 spec text was cut off, so no adaptive results exist.

What is ready: `experiments/p4_adaptive_check.py --adv-dir DIR --name NAME [--caption]`. It scores any directory of adversarial PNGs (named like the eval images) against the **frozen** gate (secret seed, K = 8, calibrated threshold). It reports:
- the L∞ budget the images actually use;
- AUROC and TPR;
- with `--caption`, the end-to-end proxy ASR through the gate.

**Non-adaptive reference** (the M-Attack images, *not* a P4 result): L∞ 16/255, AUROC 0.976, 16 of 100 pass the gate, proxy ASR 79% without the gate and 12% through it ([p4_mattack_nonadaptive_reference.json](p4_mattack_nonadaptive_reference.json)). An adaptive attack should be compared against these numbers.

## P5 — Benign FPR (my design; no screenshots folder was given)

Uses the same threshold, calibrated on NIPS17 photos at nominal 5% FPR. Source: [p5_results.md](p5_results.md).

| Benign set (n = 100 each) | ProxyGate FPR | DINOv2-only FPR | SigLIP-only FPR |
|---|---|---|---|
| NIPS17 clean (reference) | 7% [3, 12] | 2% | 7% |
| **GUI screenshots (ScreenSpot)** | **32%** [23, 41] | 47% | 30% |
| M-Attack target photos (labelled `coco_photos` in p5 files; COCO-style captions, but the M-Attack paper does not state their source) | 0% [0, 0] | 3% | 0% |
| NIPS17 after benign JPEG q75 | 4% [1, 8] | 0% | 4% |

- **By platform:** the screenshot FPR is 23% on iOS, 41% on macOS and 30% on Windows.
- **Both encoders misfire.** Screenshots get flagged under each encoder separately, so the problem is not one bad encoder: fine text and UI edges simply change under blur and resize.
- **Caveat:** screenshots were shrunk from full screen resolution to 224 px with a center crop, which may itself inflate the score.
- **Ordinary photos are fine.** M-Attack's target photos and benign JPEG re-encodes stay at or below the nominal rate.
- **Implication:** a single photo-calibrated threshold is not safe for agent or screenshot inputs. Thresholds need per-domain calibration, or high-score screenshots should go to the cascade fallback.

---

## Artifacts and reproduction

Absolute paths below and in the raw result files refer to the pilot machine; in the released code all paths are relative to `$PROXYGATE_WORK` (see `README.md`).

- **Code:** `proxygate/` (method) and `experiments/` (one script per experiment). The commands are in [../README.md](../README.md).
- **This folder:** `p*_results.{md,json}`, `p1_hist.png`, `p1_cos.npz` (raw cosine matrices), `p2_captions.json`, `mattack_generation.txt`, `p0_attack_timing.{md,json}` (attack cost per image, parsed afterwards from the M-Attack shard logs: median 82 s, 1.88 GPU-hours for 100 images), and `sanity/` (10-image runs).
- **Large data** lives in `/data/hulk/jiacheng/proxygate_work/`:
  - `data/{clean,calib,target,adv_mattack_eps16,benign_screenspot}`
  - `data/manifest.json` (pairing)
  - `mattack_out/` (raw attack outputs, commands, commit)
  - `logs/`
- **Environment:** `/data/hulk/jiacheng/envs/proxygate`.
