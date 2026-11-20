"""Figure: end-to-end judge ASR (Qwen, core pairs) vs. clean utility loss for every defense
(results/main/fig_pareto.pdf). Numbers from results/main/m3_end_to_end.json."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "results", "main")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"mattack": ("M-Attack", "#2a78d6", "o"), "foa": ("FOA-Attack", "#eb6834", "s")}
LABEL = {"no defense": "none", "always-on blur_1.0": r"blur $\sigma$=1", "always-on blur_2.0": r"blur $\sigma$=2",
         "always-on jpeg_75": "JPEG 75", "always-on jpeg_50": "JPEG 50", "gate v2": "gate v2", "gate v1": "gate v1"}
# label placement (dx in loss units, dy in ASR points, horizontal alignment), chosen to avoid overlaps
POS = {"no defense": (0.008, -1, "left"), "always-on blur_1.0": (0.008, -9, "left"),
       "always-on blur_2.0": (-0.006, 9, "right"), "always-on jpeg_75": (0.008, 0, "left"),
       "always-on jpeg_50": (0.008, 6, "left"), "gate v2": (0.008, 2, "left"), "gate v1": (0.008, 0, "left")}


def main():
    d = json.load(open(os.path.join(OUT, "m3_end_to_end.json")))
    loss = {k: (v["refusal_core"][0] if "refusal_core" in v else v["judge_loss_core"][0]) for k, v in d["clean"].items()}
    loss["no defense"] = 0.0
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"],
                         "font.size": 7, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
    fig, ax = plt.subplots(figsize=(3.25, 1.85))
    for k in LABEL:  # thin connector between the two attacks under the same defense
        ax.plot([loss[k]] * 2, [100 * d["judge"][a]["asr"][k][0] for a in SERIES], color=MUTED, lw=0.6, zorder=2)
    for atk, (name, col, mk) in SERIES.items():
        asr = d["judge"][atk]["asr"]
        xs = [loss[k] for k in LABEL]
        ys = [100 * asr[k][0] for k in LABEL]
        if atk == "foa":  # hollow, so a coinciding M-Attack point stays visible
            ax.scatter(xs, ys, s=30, marker=mk, facecolor="none", edgecolor=col, linewidth=1.1, zorder=4, label=name)
        else:
            ax.scatter(xs, ys, s=18, marker=mk, color=col, edgecolor="white", linewidth=0.6, zorder=3, label=name)
    for k, lab in LABEL.items():
        y = max(100 * d["judge"][a]["asr"][k][0] for a in SERIES)
        dx, dy, ha = POS[k]
        ax.annotate(lab, (loss[k] + dx, y + dy), ha=ha, va="center", color=INK, fontsize=6.5,
                    fontweight="bold" if k == "gate v2" else "normal")
    ax.set_xlabel("clean utility loss (lower is better)", color=INK)
    ax.set_ylabel("judge ASR, % (lower is better)", color=INK)
    ax.set_xlim(-0.012, 0.29)
    ax.set_ylim(-3, 95)
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=2)
    ax.legend(frameon=False, loc="upper right", handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(OUT, "fig_pareto.pdf"))
    fig.savefig(os.path.join(OUT, "fig_pareto.png"), dpi=200)


if __name__ == "__main__":
    main()
