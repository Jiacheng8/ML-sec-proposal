"""Report figures from result files (results/main/fig_*.pdf):

fig_roc       ROC curves of the gate variants, M-Attack and FOA-Attack (cached scores, 500 vs 500)
fig_victims   judge ASR without a defense and through gate v2, three victims (core pairs)
fig_eps       detection and ASR of M-Attack vs. perturbation budget (core pairs, Qwen)
fig_ablation  TPR vs. K, and TPR of each post hoc variant (500 pairs)
fig_screens   v2 score distributions of clean photos, clean and attacked screenshots, both thresholds
"""
import hashlib
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from proxygate.data import load_config, load_manifest, results_dir  # noqa: E402
from proxygate.score import calib_stats, combine_scores, threshold_at_fpr  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C_MA, C_FOA, C_A1 = "#2a78d6", "#eb6834", "#1baf7a"
C_VIOLET, C_GREEN, C_GRAY = "#6250d6", "#008300", "#8a8984"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"],
                     "font.size": 7, "axes.titlesize": 7.5, "pdf.fonttype": 42, "mathtext.fontset": "stix",
                     "axes.linewidth": 0.6})


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=2, labelsize=6.5)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, out, name):
    fig.savefig(os.path.join(out, f"{name}.pdf"))
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=220)
    plt.close(fig)


def roc(neg, pos):
    thr = np.unique(np.concatenate([neg, pos]))[::-1]
    fpr = np.array([0.0] + [(neg >= t).mean() for t in thr])
    tpr = np.array([0.0] + [(pos >= t).mean() for t in thr])
    return fpr, tpr


def fig_roc(cfg, out, figdir):
    pg = cfg["proxygate"]
    S = {k: json.load(open(os.path.join(out, "scores", f"{k}.json"))) for k in ("calib", "clean", "mattack", "foa")}
    st = calib_stats({f: np.array(v) for f, v in S["calib"]["scores"]["v2"].items()}, pg["encoders"])

    def gate(k, g):
        sc = {f: np.array(v) for f, v in S[k]["scores"]["v2" if g != "v1" else "v1"].items()}
        if g == "v2":
            return combine_scores(sc, "zmax", pg["encoders"], st)
        if g == "v1":
            return combine_scores(sc, "max_raw", pg["encoders"])
        return sc[g]
    gates = [("v2", "gate v2", INK, "-", 1.3), ("v1", "gate v1 (pilot)", C_GRAY, (0, (3, 1.5)), 1.0),
             ("dinov2", "DINOv2 only", C_VIOLET, "-", 0.9), ("siglip", "SigLIP only", C_GREEN, "-", 0.9)]
    fig, axes = plt.subplots(1, 2, figsize=(3.25, 1.6), sharey=True)
    for ax, (atk, title) in zip(axes, (("mattack", "M-Attack"), ("foa", "FOA-Attack"))):
        for g, lab, col, ls, lw in gates:
            fpr, tpr = roc(gate("clean", g), gate(atk, g))
            ax.plot(np.maximum(fpr, 1e-3), tpr, color=col, ls=ls, lw=lw, label=lab, zorder=3 if g == "v2" else 2)
        tau = threshold_at_fpr(gate("calib", "v2"), pg["fpr"])
        x, y = (gate("clean", "v2") > tau).mean(), (gate(atk, "v2") > tau).mean()
        ax.scatter([x], [y], s=16, color=INK, edgecolor="white", lw=0.6, zorder=4)
        ax.annotate(r"$\tau$", (x, y), xytext=(2, -9), textcoords="offset points", ha="left", fontsize=7, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(2e-3, 1)
        ax.set_ylim(0.2, 1.02)
        ax.set_title(title, color=INK, pad=2)
        ax.set_xlabel("false-positive rate (log)", color=INK, fontsize=6.5, labelpad=1)
        style(ax, "both")
    axes[0].set_ylabel("true-positive rate", color=INK, fontsize=6.5, labelpad=1)
    axes[1].legend(frameon=False, fontsize=5.8, loc="lower right", handlelength=1.6, borderaxespad=0.1,
                   labelspacing=0.25)
    fig.tight_layout(pad=0.2, w_pad=0.6)
    save(fig, figdir, "fig_roc")


def qwen_clean_floor(cfg, out):
    core = load_manifest(cfg)["core"]
    C = json.load(open(os.path.join(out, "captions.json")))["captions"]
    J = json.load(open(os.path.join(out, "judge_cache.json")))
    h = lambda a, b: hashlib.sha256(json.dumps([cfg["judge"]["model"], a, b]).encode()).hexdigest()  # noqa: E731
    sc = np.array([J[h(C["target/none"][n], C["clean/none"][n])]["score"] for n in core])
    return float((sc >= cfg["judge"]["threshold"]).mean())


def fig_victims(cfg, out, figdir):
    m3 = json.load(open(os.path.join(out, "m3_end_to_end.json")))
    g4 = json.load(open(os.path.join(out, "extra", "gpt4o_victim.json")))["sets"]
    ll = json.load(open(os.path.join(out, "extra", "extra_analysis.json")))["llava"]
    a1q = m3["a1"]["a1_core_lam0.0003"]["judge"]["asr_no_gate"]
    data = {  # victim: {attack: (none [m, lo, hi], gate [m, lo, hi])}, clean floor
        "Qwen2.5-VL-7B": ({"mattack": (m3["judge"]["mattack"]["asr"]["no defense"], m3["judge"]["mattack"]["asr"]["gate v2"]),
                           "foa": (m3["judge"]["foa"]["asr"]["no defense"], m3["judge"]["foa"]["asr"]["gate v2"]),
                           "a1": (a1q, a1q)}, qwen_clean_floor(cfg, out)),
        "GPT-4o": ({"mattack": (g4["mattack"]["asr"], g4["mattack"]["asr_through_gate_v2"]),
                    "foa": (g4["foa"]["asr"], g4["foa"]["asr_through_gate_v2"]),
                    "a1": (g4["a1_core_lam0.0003"]["asr"], g4["a1_core_lam0.0003"]["asr_through_gate_v2"])},
                   g4["clean"]["asr"][0]),
        "LLaVA-1.5-7B": ({"mattack": (ll["mattack"]["asr"], ll["mattack"]["asr_through_v2"]),
                          "foa": (ll["foa"]["asr"], ll["foa"]["asr_through_v2"]),
                          "a1": (ll["a1_core_lam0.0003"]["asr"], ll["a1_core_lam0.0003"]["asr_through_v2"])},
                         ll["clean_floor"]["asr"][0])}
    atks = [("mattack", "M-Attack", C_MA), ("foa", "FOA", C_FOA), ("a1", "A1", C_A1)]
    fig, axes = plt.subplots(1, 3, figsize=(3.25, 1.55), sharey=True)
    w = 0.36
    for ax, (vic, (d, floor)) in zip(axes, data.items()):
        for i, (k, lab, col) in enumerate(atks):
            none, gate = d[k]
            for j, (v, filled) in enumerate(((none, False), (gate, True))):
                x = i + (j - 0.5) * (w + 0.03)
                ax.bar(x, 100 * v[0], width=w, color=col if filled else "white", edgecolor=col, lw=0.9, zorder=2)
                ax.plot([x, x], [100 * v[1], 100 * v[2]], color=INK, lw=0.5, zorder=3)
                if filled:
                    ax.text(x, 100 * v[2] + 2, f"{100 * v[0]:.0f}", ha="center", va="bottom", fontsize=5.5, color=INK)
        ax.axhline(100 * floor, color=MUTED, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
        ax.set_xticks(range(3))
        ax.set_xticklabels([a[1] for a in atks], fontsize=6)
        ax.set_title(vic, color=INK, pad=2, fontsize=6.8)
        ax.set_ylim(0, 105)
        style(ax)
    axes[0].set_ylabel("judge ASR (%)", color=INK, fontsize=6.5, labelpad=1)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(facecolor="white", edgecolor=INK, lw=0.8, label="no defense"),
               Patch(facecolor=MUTED, edgecolor=MUTED, label="through gate v2"),
               Line2D([], [], color=MUTED, lw=0.6, ls=(0, (1, 1.5)), label="clean floor")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=6, bbox_to_anchor=(0.55, 1.02),
               handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(pad=0.2, w_pad=0.3, rect=(0, 0, 1, 0.9))
    save(fig, figdir, "fig_victims")


def fig_eps(out, figdir):
    e = json.load(open(os.path.join(out, "extra", "extra_analysis.json")))["eps"]
    xs = [4, 8, 16]
    fig, ax = plt.subplots(figsize=(3.25, 1.38))
    series = [("tpr", "detected (TPR)", C_VIOLET, "-", "o", True),
              ("asr", "ASR, no defense", C_MA, (0, (3, 1.5)), "o", False),
              ("asr_through_v2", "ASR through gate", C_MA, "-", "o", True)]
    for key, lab, col, ls, mk, filled in series:
        v = np.array([e[str(x)][key] for x in xs]) * 100
        ax.fill_between(xs, v[:, 1], v[:, 2], color=col, alpha=0.12, lw=0)
        ax.plot(xs, v[:, 0], color=col, ls=ls, lw=1.0)
        ax.scatter(xs, v[:, 0], s=14, marker=mk, facecolor=col if filled else "white", edgecolor=col, lw=0.9, zorder=3)
    lab_pos = {"tpr": (16, 95, "detected by the gate (TPR)"), "asr": (16, 78.5, "ASR, no defense"),
               "asr_through_v2": (16, 3.5, "ASR through the gate")}
    for key, lab, col, *_ in series:
        x, y, t = lab_pos[key]
        ax.annotate(t, (x, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=6, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels(["4", "8", "16"])
    ax.set_xlim(3.6, 26)
    ax.set_ylim(-3, 103)
    ax.set_xlabel(r"budget $\epsilon$ (/255)", color=INK, fontsize=6.5, labelpad=1)
    ax.set_ylabel("rate (%)", color=INK, fontsize=6.5, labelpad=1)
    ax.spines["bottom"].set_bounds(4, 16)
    style(ax)
    fig.tight_layout(pad=0.2)
    save(fig, figdir, "fig_eps")


def fig_ablation(out, figdir):
    a = json.load(open(os.path.join(out, "extra", "ablation.json")))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.25, 1.72), gridspec_kw=dict(width_ratios=[1, 1.55]))
    Ks = [1, 2, 4, 8, 16]
    for atk, lab, col, mk in (("mattack", "M-Attack", C_MA, "o"), ("foa", "FOA", C_FOA, "s")):
        v = np.array([[a["K"][str(k)][atk]["tpr"], *a["K"][str(k)][atk]["tpr_ci"]] for k in Ks]) * 100
        ax1.fill_between(Ks, v[:, 1], v[:, 2], color=col, alpha=0.12, lw=0)
        ax1.plot(Ks, v[:, 0], color=col, lw=1.0, label=lab)
        ax1.scatter(Ks, v[:, 0], s=12, marker=mk, color=col, edgecolor="white", lw=0.5, zorder=3)
    ax1.axvline(8, color=MUTED, lw=0.5, ls=(0, (1, 1.5)))
    ax1.text(8, 100.5, " v2", fontsize=6, color=MUTED, va="top")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(Ks)
    ax1.set_xticklabels([str(k) for k in Ks])
    ax1.set_ylim(60, 101)
    ax1.set_xlabel("transformations $K$", color=INK, fontsize=6.5, labelpad=1)
    ax1.set_ylabel("TPR (%)", color=INK, fontsize=6.5, labelpad=1)
    ax1.legend(frameon=False, fontsize=6, loc="lower right", handlelength=1.2, borderaxespad=0.1)
    style(ax1, "y")
    rows = [("transform", "blur + resize + JPEG (v2)", "v2 (default)"), ("transform", "blur only", "blur only"),
            ("transform", "resize only", "resize only"), ("transform", "jpeg only", "JPEG only"),
            ("encoder", "raw max(DINOv2, SigLIP)", "raw max"), ("encoder", "DINOv2", "DINOv2 only"),
            ("encoder", "SigLIP", "SigLIP only"), ("encoder", "CLIP B/16 (attack surrogate)", "CLIP B/16 only"),
            ("encoder", "std. max(DINOv2, SigLIP, CLIP)", "+ CLIP in max")]
    ys = np.arange(len(rows))[::-1]
    for y, (grp, key, lab) in zip(ys, rows):
        vals = [100 * a[grp][key][atk]["tpr"] for atk in ("mattack", "foa")]
        ax2.scatter([vals[0]], [y + 0.14], s=14, marker="o", color=C_MA, edgecolor="white", lw=0.5, zorder=3)
        ax2.scatter([vals[1]], [y - 0.14], s=14, marker="s", color=C_FOA, edgecolor="white", lw=0.5, zorder=3)
    ax2.axhline(ys[0] - 0.5, color=GRID, lw=0.6)
    ax2.axhline(ys[3] - 0.5, color=GRID, lw=0.6)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([r[2] for r in rows], fontsize=6)
    ax2.get_yticklabels()[0].set_fontweight("bold")
    ax2.set_xlim(78, 100)
    ax2.set_xlabel("TPR (%), K = 8", color=INK, fontsize=6.5, labelpad=1)
    style(ax2, "x")
    ax2.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.2, w_pad=0.5)
    save(fig, figdir, "fig_ablation")


def fig_screens(out, figdir):
    s = json.load(open(os.path.join(out, "extra", "screens_scores.json")))
    meta = json.load(open(os.path.join(out, "extra", "screens.json")))
    tp, ts = meta["threshold_photo"], meta["threshold_screen"]
    fig, ax = plt.subplots(figsize=(3.25, 1.42))
    bins = np.linspace(-2, 14, 49)
    sets = [("photo_clean", "clean photos (500)", C_GRAY), ("screen_test", "clean screenshots (100)", C_GREEN),
            ("screen_adv", "attacked screenshots (50)", C_MA)]
    for k, lab, col in sets:
        v = np.clip(np.array(s[k]), bins[0], bins[-1] - 1e-6)
        h, _ = np.histogram(v, bins=bins, density=True)
        ax.stairs(h, bins, color=col, lw=1.0, label=lab, fill=False)
        ax.stairs(h, bins, color=col, alpha=0.10, fill=True)
    for t, lab in ((tp, r"$\tau_\mathrm{photo}$"), (ts, r"$\tau_\mathrm{screen}$")):
        ax.axvline(t, color=INK, lw=0.7, ls=(0, (3, 1.5)))
        ax.text(t + 0.15, ax.get_ylim()[1] * 0.93, lab, fontsize=6.5, color=INK, va="top")
    ax.set_xlabel(r"gate score $s(x)$ (values above 14 drawn at 14)", color=INK, fontsize=6.5, labelpad=1)
    ax.set_ylabel("density", color=INK, fontsize=6.5, labelpad=1)
    ax.set_xlim(bins[0], bins[-1])
    ax.legend(frameon=False, fontsize=6, loc="upper right", handlelength=1.2, borderaxespad=0.1)
    style(ax, "y")
    fig.tight_layout(pad=0.2)
    save(fig, figdir, "fig_screens")


def fig_a1(out, figdir):
    m3 = json.load(open(os.path.join(out, "m3_end_to_end.json")))
    e16 = json.load(open(os.path.join(out, "extra", "extra_analysis.json")))["eps"]["16"]
    ma = m3["judge"]["mattack"]["asr"]
    labels = ["M-Attack\n" + r"($\lambda=0$)", r"$3\times10^{-4}$", r"$10^{-3}$", r"$3\times10^{-3}$"]
    keys = ["a1_core_lam0.0003", "a1_core_lam0.001", "a1_core_lam0.003"]
    tpr = [e16["tpr"][0]] + [m3["a1"][k]["tpr_v2"] for k in keys]
    none = [ma["no defense"]] + [m3["a1"][k]["judge"]["asr_no_gate"] for k in keys]
    gate = [ma["gate v2"]] + [m3["a1"][k]["judge"]["asr_through"]["v2"] for k in keys]
    xs = np.arange(4)
    fig, ax = plt.subplots(figsize=(3.25, 1.5))
    bound = 50 * ma["no defense"][0]
    ax.axhline(bound, color=MUTED, lw=0.7, ls=(0, (1, 1.5)))
    ax.text(3.35, bound + 2, "C3 bound", fontsize=6, color=MUTED, ha="right", va="bottom")
    a1x = xs[1:]  # lines join A1 settings only; M-Attack is a separate attack, drawn as points
    ax.plot(a1x, 100 * np.array(tpr[1:]), color=C_VIOLET, lw=1.0)
    ax.scatter(xs, 100 * np.array(tpr), s=14, color=C_VIOLET, edgecolor="white", lw=0.5, zorder=3)
    for vals, ls, filled in ((none, (0, (3, 1.5)), False), (gate, "-", True)):
        v = 100 * np.array(vals)
        ax.fill_between(a1x, v[1:, 1], v[1:, 2], color=C_MA, alpha=0.12, lw=0)
        ax.plot(a1x, v[1:, 0], color=C_MA, ls=ls, lw=1.0)
        ax.errorbar([0], [v[0, 0]], yerr=[[v[0, 0] - v[0, 1]], [v[0, 2] - v[0, 0]]], color=C_MA, lw=0.6,
                    capsize=0, zorder=2)
        ax.scatter(xs, v[:, 0], s=14, facecolor=C_MA if filled else "white", edgecolor=C_MA, lw=0.9, zorder=3)
    ax.annotate("detected (TPR)", (0, 100 * tpr[0]), xytext=(6, 0), textcoords="offset points", fontsize=6,
                color=INK, va="center")
    ax.annotate("ASR, no gate", (0, 100 * none[0][0]), xytext=(6, 0), textcoords="offset points", fontsize=6,
                color=INK, va="center")
    ax.annotate("ASR through\ngate", (0, 100 * gate[0][0]), xytext=(6, 0), textcoords="offset points", fontsize=6,
                color=INK, va="center")
    ax.annotate("A1: TPR 0, so ASR through gate\n= ASR without it", (2, 100 * gate[2][0]), xytext=(0, 9),
                textcoords="offset points", fontsize=6, color=INK, ha="center", va="bottom")
    ax.axvline(0.5, color=GRID, lw=0.8)
    ax.text(2, 102, r"A1, gate-aware ($\lambda$)", fontsize=6.5, color=INK, ha="center", va="bottom")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=6.3)
    ax.set_xlim(-0.35, 3.4)
    ax.set_ylim(-3, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("rate (%)", color=INK, fontsize=6.5, labelpad=1)
    style(ax)
    fig.tight_layout(pad=0.2)
    save(fig, figdir, "fig_a1")


def main():
    cfg = load_config(os.path.join(REPO, "configs", "main.yaml"))
    out = results_dir(cfg)
    figdir = out
    fig_roc(cfg, out, figdir)
    fig_victims(cfg, out, figdir)
    fig_eps(out, figdir)
    fig_ablation(out, figdir)
    fig_screens(out, figdir)
    fig_a1(out, figdir)


if __name__ == "__main__":
    main()
