"""Figure: distribution of the v2 gate score (zmax) for clean test photos, A0 attacks and A1 (lambda = 3e-4).

Writes results/main/fig_scores_v2.pdf (print size for one ICML column). Reads results/main/scores/*.json.
"""
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(REPO, "results", "main")
ENC = ["dinov2", "siglip"]
SERIES = [  # (score file, label, categorical slot colour; fixed order)
    ("clean", "clean photos", "#2a78d6"),
    ("mattack", "M-Attack", "#eb6834"),
    ("foa", "FOA-Attack", "#1baf7a"),
    ("a1_core_lam0.0003", "A1, $\\lambda{=}3{\\times}10^{-4}$", "#eda100"),
]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#c8c7c2", "#ffffff"


def zmax():
    S = {k: json.load(open(os.path.join(R, "scores", f"{k}.json"))) for k in ["calib"] + [s[0] for s in SERIES]}
    cal = {f: np.array(S["calib"]["scores"]["v2"][f]) for f in ENC}
    st = {f: (cal[f].mean(), cal[f].std() + 1e-12) for f in ENC}

    def z(k):
        return np.max([(np.array(S[k]["scores"]["v2"][f]) - st[f][0]) / st[f][1] for f in ENC], axis=0)
    return {k: z(k) for k in S}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"],
                         "font.size": 7, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
    Z = zmax()
    thr = float(np.quantile(Z["calib"], 0.95))
    bins = np.arange(-2.0, 36.01, 0.5)
    fig, ax = plt.subplots(figsize=(3.25, 1.75), facecolor=SURF)
    for key, label, col in SERIES:
        v = np.clip(Z[key], bins[0], bins[-1] - 1e-6)
        h, e = np.histogram(v, bins=bins, density=True)
        ax.stairs(h, e, color=col, lw=1.0, fill=False)
        ax.stairs(h, e, color=col, alpha=0.18, fill=True, lw=0)
    ax.axvline(thr, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.text(thr + 0.4, ax.get_ylim()[1] * 0.93, "threshold $\\tau$ (5% FPR)", color=INK2, fontsize=6.5, va="top")
    # direct labels (identity never by colour alone; the legend repeats them)
    ax.annotate("A1 and clean", xy=(-0.6, ax.get_ylim()[1] * 0.70), xytext=(4.5, ax.get_ylim()[1] * 0.62),
                fontsize=6.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    ax.text(14, ax.get_ylim()[1] * 0.22, "M-Attack, FOA", fontsize=6.5, color=INK)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_xlabel("gate score $s(x)$ of v2 (values above 36 drawn at 36)", color=INK2)
    ax.set_ylabel("density", color=INK2)
    ax.tick_params(colors=INK2, width=0.5, length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
        ax.spines[s].set_linewidth(0.5)
    handles = [plt.Line2D([], [], color=c, lw=1.5) for _, _, c in SERIES]
    ax.legend(handles, [s[1] for s in SERIES], frameon=False, fontsize=6.5, loc="center right",
              bbox_to_anchor=(1.0, 0.55), labelcolor=INK, handlelength=1.4)
    fig.tight_layout(pad=0.3)
    out = os.path.join(R, "fig_scores_v2.pdf")
    fig.savefig(out, facecolor=SURF)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200, facecolor=SURF)
    print(out, "threshold", round(thr, 3))


if __name__ == "__main__":
    sys.exit(main())
