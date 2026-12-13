# ProxyGate

A cheap black-box consistency gate against targeted transfer attacks (e.g. M-Attack) on large
vision–language models. The gate runs before the API call. For an image $x$ (224×224, in $[0,1]$),
it draws $K$ mild transformations $t_k$ once from a secret seed and computes, for each proxy encoder
$f \in$ {DINOv2-B, SigLIP-B},

$$s_f(x) = 1 - \frac{1}{K}\sum_k \cos\big(f(x), f(t_k(x))\big).$$

It refuses the image if the combined score exceeds the 95th percentile of clean calibration scores
(5% FPR); otherwise it forwards the image **unmodified**. CLIP B/16 is scored as a diagnostic only.

This repository contains the pilot experiments (P1–P5) behind a course project proposal, and the
pre-registered **main evaluation** on fresh data (see [Main evaluation](#main-evaluation) below). The
full write-up of the pilot is [`results/SUMMARY.md`](results/SUMMARY.md).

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

## Main evaluation

Pre-registered: the gate, the data split, the metrics and four decision rules were frozen in
[`results/main/FROZEN.md`](results/main/FROZEN.md) on 2026-11-19, **before any image of the fresh split
was attacked or scored**. The commit that adds that file is the freeze point
(`git log -- results/main/FROZEN.md`).

**Setup.** 500 fresh test pairs and 300 calibration photos from M-Attack's 1000-image release, with the
200 pilot images excluded by pixel hash. Attacks: M-Attack and FOA-Attack (published code, unmodified,
ε = 16/255) on all 500 pairs; FOA-Attack played no role in the design. A1, our gate-aware attack, runs
on a 200-pair core subset. Victim: Qwen2.5-VL-7B-Instruct. Attack success is judged by GPT-4o
(`gpt-4o-2024-08-06`, M-Attack's protocol, success if similarity ≥ 0.3) on the core subset; every judge
reply is cached in `results/main/judge_cache.json`. Gate v2 is the primary gate; v1 (the pilot
specification) is reported alongside it. The transform seed is private and is never written to `results/`.

| Rule (pre-registered) | Result | Numbers |
|---|---|---|
| C1 Detection: TPR ≥ 0.90 on both attacks, clean FPR ≤ 7% | **held** | TPR 0.96 (M-Attack), 0.97 (FOA); FPR 4.0% on 500 clean photos |
| C2 Cost: ≥ 10× cheaper than MirrorCheck and VALD (the proposal's claim; not re-run, see `FROZEN.md`) | **held** (on their reported costs) | 19.4 ms/image at batch 1, 3.7% of one Qwen call |
| Pareto: no always-on blur/JPEG at least as good on ASR and clean loss | **held** | ASR on Qwen 78.5% → 3.5% (M-Attack), 85.0% → 3.0% (FOA); best always-on (blur σ = 2): 6.5% / 7.5% at clean loss 0.247 vs. the gate's 0.030 |
| C3 Adaptive: A1's ASR through the gate ≤ ½ of undefended M-Attack | **failed** | A1 is detected 0% of the time and keeps 55–61% ASR (bound: 39%) |

Main results: [`m1_detect.md`](results/main/m1_detect.md) (detection),
[`m3_end_to_end.md`](results/main/m3_end_to_end.md) (end to end, A1, judge/proxy agreement),
[`p3_latency_n100.md`](results/main/p3_latency_n100.md) (cost). Figures: `results/main/fig_*.pdf`.

**Additional, post hoc experiments** (not pre-registered; in `results/main/extra/` and
`results/main/llava/`): GPT-4o and LLaVA-1.5-7B as victims, smaller budgets (ε = 4, 8), ablations of K,
transform type and encoders, GUI screenshots with per-domain calibration, a two-sided gate, and the
qualitative examples.

**Deviations from the frozen plan** are logged in the "Amendments" section of `FROZEN.md`: (1) before
any judge call, the judge's success rule was aligned with M-Attack's code (similarity ≥ 0.3 rather
than > 0.3); (2) after the main results were known, the additional experiments above were added and
labelled as not pre-registered; the gate itself was not changed. (`FROZEN.md` also mentions a
`results/main/SUMMARY.md`, which was never written; the Amendments section and this README take its
place.)

### Reproducing the main evaluation
Set a private seed (`export PROXYGATE_SECRET_SEED=<private integer>`, or put it in
`$PROXYGATE_WORK/.secret_seed`) and, for the judge, an OpenAI key in `$PROXYGATE_WORK/.openai_key`.
Neither is ever printed or written to `results/`. All scripts read `configs/main.yaml` by default, and
every step caches its outputs, so it can be re-run safely.
```bash
python experiments/main/m0_prepare_split.py                     # fresh split, pilot images excluded
ATTACK=mattack bash experiments/main/gen_attack.sh "0 1 2 3"    # published attacks, one shard per GPU
ATTACK=foa     bash experiments/main/gen_attack.sh "0 1 2 3"
for a in mattack foa; do python experiments/main/m0_collect_adv.py --attack $a; done
bash experiments/main/run_a1_select.sh                           # A1: choose lambda on 20 held-out pairs
for lam in 0.0003 0.001 0.003; do python experiments/main/a1_adaptive.py --subset core --lam $lam; done
python experiments/main/m2_caption.py                            # Qwen descriptions (all sets, all defenses)
python experiments/main/m1_detect.py                             # detection
python experiments/main/m4_judge.py --dry-run                    # count judge calls and worst-case cost first
python experiments/main/m4_judge.py                              # GPT-4o judge (hard budget in configs/main.yaml)
python experiments/main/m3_end_to_end.py                         # end to end, Pareto, A1
python experiments/p3_latency.py --config configs/main.yaml --limit 100   # cost (use an idle GPU)
python experiments/main/plot_figures.py && python experiments/main/plot_pareto.py && python experiments/main/plot_scores.py
```
`experiments/main/run_rest.sh` runs the same steps unattended. The post hoc experiments are
`x_gpt4o_victim.py`, `x_ablation.py`, `x_screens.py` (`prepare`, then `evaluate`), `x_twosided.py`,
`x_examples.py` and `x_analysis.py`; `run_extra.sh` and `run_llava.sh` show the order used
(LLaVA uses `configs/main_llava.yaml`).

## Layout
```
proxygate/    transforms.py  encoders.py  score.py       the gate
              data.py  metrics.py  victim.py              config/data loading, bootstrap metrics, victim LVLM
experiments/  p0_prepare_data.py  gen_mattack.sh  p0_collect_adv.py  p0_attack_timing.py
              p1_detect.py  p2_blur_baseline.py  p2b_end_to_end.py  p3_latency.py
              p4_adaptive_check.py  p5_benign_fpr.py      pilot
experiments/main/                                         main evaluation (m0–m4, a1_adaptive), post hoc (x_*), figures
configs/      default.yaml                               pilot: paths, seeds, transform ranges, victim, bootstrap
              main.yaml  main_llava.yaml                 main evaluation (gate v2, split, judge, budget)
results/      tables (.md), raw numbers (.json), figure, caption cache, sanity/ (10-image runs)   pilot
results/main/ FROZEN.md, result tables and JSON, cached scores/descriptions/judge replies, figures
              extra/  llava/                             post hoc experiments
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

**Not included in the pilot:** an adaptive attack. `p4_adaptive_check.py` only scores a directory of
attack images against the frozen gate, and the pilot used it on the non-adaptive M-Attack images as a
reference. The main evaluation adds one (A1, `experiments/main/a1_adaptive.py`).

## Acknowledgments and licenses
This code is released under the MIT License (see `LICENSE`). It calls, but does not include,
M-Attack (MIT License). The benign screenshots come from ScreenSpot
([`bevaya/ScreenSpot`](https://huggingface.co/datasets/bevaya/ScreenSpot), Apache-2.0), and the
models come from the Hugging Face Hub under their own licenses.
