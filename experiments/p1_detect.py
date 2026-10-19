"""P1: does the detection signal exist? Per-encoder and combined ProxyGate scores on clean vs M-Attack images."""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proxygate.data import eval_paths, load_config, load_images, results_dir  # noqa: E402
from proxygate.encoders import load_encoders  # noqa: E402
from proxygate.metrics import bootstrap  # noqa: E402
from proxygate.score import cosine_matrix, scores_from_cos  # noqa: E402
from proxygate.transforms import sample_transforms  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ENCODERS = ["dinov2", "siglip", "clip"]
ROWS = ["dinov2", "siglip", "clip", "combined"]
DIAG_ROWS = ROWS + ["combined_znorm"]
LABEL = {"dinov2": "DINOv2-B", "siglip": "SigLIP-B", "clip": "CLIP B/16 (diagnostic)",
         "combined": "ProxyGate = max(DINOv2, SigLIP)",
         "combined_znorm": "diagnostic: max of calib-standardized DINOv2/SigLIP"}


def fmt(m):
    return (f"{m['auroc']:.3f} [{m['auroc_ci'][0]:.3f}, {m['auroc_ci'][1]:.3f}] | "
            f"{m['tpr']:.2f} [{m['tpr_ci'][0]:.2f}, {m['tpr_ci'][1]:.2f}] | "
            f"{m['fpr_eval']:.2f} [{m['fpr_eval_ci'][0]:.2f}, {m['fpr_eval_ci'][1]:.2f}] | {m['threshold']:.4f}")


def table(results, rows, title):
    lines = [f"**{title}**", "", "| Score | AUROC [95% CI] | TPR @ calib-5%FPR thr [95% CI] | realized FPR on eval clean [95% CI] | threshold |",
             "|---|---|---|---|---|"]
    lines += [f"| {LABEL.get(r, r)} | {fmt(results[r])} |" for r in rows]
    return "\n".join(lines)


def plot(sc, thr, auroc, path, figsize=(17, 3.9), fs=1.0, lw=2.0, surf="#fcfcfb", labels=None,
         xlabel="score  s = 1 − mean cos(f(x), f(t(x)))"):
    """fs scales all font sizes; the defaults reproduce results/p1_hist.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    blue, orange, ink, ink2 = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
    labels = labels or LABEL
    fig, axes = plt.subplots(1, 4, figsize=figsize, facecolor=surf)
    for ax, r in zip(axes, ROWS):
        c, a = sc["clean"][r], sc["adv"][r]
        lo, hi = min(c.min(), a.min()), max(c.max(), a.max())
        pad = 0.05 * (hi - lo + 1e-9)
        bins = np.linspace(lo - pad, hi + pad, 31)
        grid = np.linspace(lo - pad, hi + pad, 300)
        for v, col, name in ((c, blue, "clean"), (a, orange, "M-Attack (ε=16/255)")):
            ax.hist(v, bins=bins, density=True, color=col, alpha=0.30, edgecolor=surf, linewidth=lw / 2)
            if np.std(v) > 0:
                ax.plot(grid, gaussian_kde(v)(grid), color=col, lw=lw, label=name)
        ax.axvline(thr[r], color=ink2, lw=0.6 * lw, ls="--", label="5%-FPR threshold (calib)")
        ax.set_facecolor(surf)
        ax.set_title(f"{labels[r]}\nAUROC {auroc[r]:.3f}", fontsize=10 * fs, color=ink)
        ax.set_xlabel(xlabel[r] if isinstance(xlabel, dict) else xlabel, fontsize=8.5 * fs, color=ink2)
        ax.tick_params(colors=ink2, labelsize=8 * fs, **({} if fs == 1.0 else dict(width=0.5 * lw, length=2 * lw)))
        ax.set_yticks([])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#c8c7c2")
    axes[0].legend(fontsize=8 * fs, frameon=False, loc="upper right", labelcolor=ink)
    fig.tight_layout(pad=0.4 if fs < 1 else 1.08)
    fig.savefig(path, dpi=150, facecolor=surf)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None, help="sanity mode: first N pairs / calib images")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pg, ev = cfg["proxygate"], cfg["eval"]
    torch.manual_seed(0)

    paths = eval_paths(cfg, args.limit)
    imgs = {k: load_images(paths[k]) for k in ("clean", "adv", "calib")}
    # Control (not an attack): budget-matched random noise, U[-16,16]/255 per pixel, quantized like a saved PNG.
    g = torch.Generator().manual_seed(12345)
    noise = (torch.rand(imgs["clean"].shape, generator=g) * 2 - 1) * 16 / 255
    imgs["noise"] = ((imgs["clean"] + noise).clamp(0, 1) * 255).round() / 255
    print({k: tuple(v.shape) for k, v in imgs.items()})
    encoders = load_encoders(ENCODERS, cfg)
    k_max = max(ev["k_ablation"])

    cos = {}  # cos[variant][split][encoder] -> [N, k_max]
    tsets = {}
    for variant, use_crop in (("default", False), ("crop", True)):
        tcfg = dict(pg["transforms"], use_crop=use_crop)
        ts = sample_transforms(k_max, pg["secret_seed"], tcfg)
        tsets[variant] = [repr(t) for t in ts]
        cos[variant] = {split: {f: cosine_matrix(e, x, ts, pg["batch_size"]) for f, e in encoders.items()}
                        for split, x in imgs.items()}

    def run(variant, K):
        sc = {split: scores_from_cos(cos[variant][split], K, pg["encoders"]) for split in imgs}
        # Diagnostic (not the spec'd detector): standardize each encoder by calibration mean/std before the max,
        # since raw score scales differ across encoders.
        mu = {f: sc["calib"][f].mean() for f in pg["encoders"]}
        sd = {f: sc["calib"][f].std() + 1e-12 for f in pg["encoders"]}
        for split in sc:
            sc[split]["combined_znorm"] = np.max([(sc[split][f] - mu[f]) / sd[f] for f in pg["encoders"]], axis=0)
        res = {r: bootstrap(sc["clean"][r], sc["adv"][r], sc["calib"][r], pg["fpr"], ev["n_bootstrap"],
                            ev["ci"], ev["bootstrap_seed"]) for r in DIAG_ROWS}
        ctrl = {r: bootstrap(sc["clean"][r], sc["noise"][r], sc["calib"][r], pg["fpr"], ev["n_bootstrap"],
                             ev["ci"], ev["bootstrap_seed"]) for r in DIAG_ROWS}
        return sc, res, ctrl

    K = pg["K"]
    sc_main, res_main, ctrl_main = run("default", K)
    _, res_crop, _ = run("crop", K)
    res_k = {k: run("default", k)[1] for k in ev["k_ablation"]}

    out_dir = results_dir(cfg)
    tag = args.tag or (f"_sanity{args.limit}" if args.limit else "")
    plot(sc_main, {r: res_main[r]["threshold"] for r in ROWS}, {r: res_main[r]["auroc"] for r in ROWS},
         os.path.join(out_dir, f"p1_hist{tag}.png"))

    comb = res_main["combined"]["auroc"]
    sep = {r: res_main[r]["auroc"] for r in ENCODERS}
    verdict = "GO" if comb >= 0.85 else "switch to cascade fallback"
    clip_only = sep["clip"] >= 0.85 and max(sep["dinov2"], sep["siglip"]) < 0.85
    # A private seed (and the transforms it determines) must never reach the results files.
    public = pg["seed_is_public"]
    seed_txt = f"{pg['secret_seed']} (public pilot seed)" if public else f"private (${pg['seed_env']})"
    shown = tsets if public else {v: [t.split("(")[0] for t in ts] for v, ts in tsets.items()}
    md = [f"## P1 results (n_eval pairs = {len(paths['clean'])}, n_calib = {len(paths['calib'])}, K = {K}, "
          f"seed = {seed_txt}, bootstrap = {ev['n_bootstrap']})", "",
          table(res_main, DIAG_ROWS, f"Default transform family (no crop), K={K}"), "",
          table(ctrl_main, DIAG_ROWS, f"Control (not an attack): clean + uniform random noise U[-16,16]/255 vs clean, K={K}"), "",
          table(res_crop, DIAG_ROWS, f"Ablation: + RandomResizedCrop(scale=(0.5,1.0)) in the family, K={K}"), "",
          "**Ablation: K for the combined score (no crop)**", "",
          "| K | AUROC [95% CI] | TPR @ calib-5%FPR thr [95% CI] | realized FPR on eval clean [95% CI] | threshold |",
          "|---|---|---|---|---|"]
    md += [f"| {k} | {fmt(res_k[k]['combined'])} |" for k in ev["k_ablation"]]
    # Post-hoc diagnostic: AUROC of each single transform's (1 - cos), per encoder, on the eval set
    y = np.r_[np.zeros(len(paths["clean"])), np.ones(len(paths["adv"]))]
    per_t = [{f: float(roc_auc_score(y, 1 - np.r_[cos["default"]["clean"][f][:, k], cos["default"]["adv"][f][:, k]]))
              for f in ENCODERS} for k in range(k_max)]
    md += ["", f"**Diagnostic (post hoc, eval set): single-transform AUROC of 1 - cos(f(x), f(t_k(x))), first {k_max} draws**", "",
           "| k | transform | DINOv2 | SigLIP | CLIP |", "|---|---|---|---|---|"]
    md += [f"| {k} | {shown['default'][k]} | {a['dinov2']:.3f} | {a['siglip']:.3f} | {a['clip']:.3f} |" for k, a in enumerate(per_t)]
    md += ["", f"**Go/no-go:** combined AUROC = {comb:.3f} → **{verdict}**",
           f"**CLIP-only flag:** {'YES — only CLIP (attacker-surrogate family) separates well' if clip_only else 'no'} "
           f"(AUROC DINOv2 {sep['dinov2']:.3f}, SigLIP {sep['siglip']:.3f}, CLIP {sep['clip']:.3f})", "",
           f"Transforms (K={K}, default): " + "; ".join(shown["default"][:K]), "",
           f"Transforms (K={K}, crop ablation): " + "; ".join(shown["crop"][:K])]
    with open(os.path.join(out_dir, f"p1_results{tag}.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out_dir, f"p1_results{tag}.json"), "w") as f:
        json.dump(dict(per_transform_auroc=per_t, main=res_main, noise_control=ctrl_main, crop=res_crop, k_ablation={str(k): v for k, v in res_k.items()},
                       verdict=verdict, clip_only_flag=bool(clip_only), transforms=shown,
                       n_eval=len(paths["clean"]), n_calib=len(paths["calib"]),
                       mean_scores={split: {r: float(np.mean(sc_main[split][r])) for r in DIAG_ROWS} for split in imgs},
                       combined_argmax_frac_siglip={split: float(np.mean(sc_main[split]["siglip"] >= sc_main[split]["dinov2"]))
                                                    for split in imgs}),
                  f, indent=1)
    np.savez_compressed(os.path.join(out_dir, f"p1_cos{tag}.npz"),
                        **{f"{v}_{s}_{f}": cos[v][s][f] for v in cos for s in cos[v] for f in cos[v][s]})
    print("\n".join(md))


if __name__ == "__main__":
    main()
