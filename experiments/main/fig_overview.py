"""Data panels and thumbnails for Figure 1 (report/figures/ov_*).

Example: core pair 221 (clean photo of trains; its M-Attack image, which Qwen describes as a giraffe;
the target giraffe photo).

(b) embedding geometry, DINOv2: the clean photo, the attacked image and their transformed copies, with
    ILLUSTRATION transforms drawn from a public seed (the evaluation's secret transforms are never
    shown). Projection onto the plane spanned by the source->target direction and the main direction
    of the remaining spread.
(c) the actual gate scores of the two images (secret seed, from results/main/scores): standardized
    per-encoder scores, their maximum s(x) and the threshold tau.
"""
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from proxygate.data import load_config, load_image, results_dir  # noqa: E402
from proxygate.encoders import load_encoders  # noqa: E402
from proxygate.score import calib_stats, threshold_at_fpr, combine_scores  # noqa: E402
from proxygate.transforms import sample_transforms  # noqa: E402

NAME, ILLU_SEED, K_ILLU = "221.png", 7, 24
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C_CLEAN, C_ADV, C_TGT = "#2a78d6", "#eb6834", "#52514e"


def main():
    cfg = load_config(os.path.join(REPO, "configs", "main.yaml"))
    p, pg = cfg["paths"], cfg["proxygate"]
    out_fig = os.path.join(REPO, "report", "figures")
    os.makedirs(out_fig, exist_ok=True)
    x_c = load_image(os.path.join(p["clean_dir"], NAME))
    x_a = load_image(os.path.join(p["adv_dirs"]["mattack"], NAME))
    x_t = load_image(os.path.join(p["target_dir"], NAME))

    # illustration transforms (public seed), v2 family
    ts = sample_transforms(K_ILLU, ILLU_SEED, dict(pg["transforms"]))
    from torchvision.utils import save_image
    shown = {}
    for t in ts:  # one thumbnail per type, of the attacked image
        if t.kind not in shown:
            shown[t.kind] = t
            save_image(t(x_a.unsqueeze(0))[0], os.path.join(out_fig, f"ov_t_{t.kind}.png"))
    save_image(x_a, os.path.join(out_fig, "ov_adv.png"))
    save_image(x_c, os.path.join(out_fig, "ov_clean.png"))
    save_image(x_t, os.path.join(out_fig, "ov_target.png"))

    enc = load_encoders(["dinov2"], cfg)["dinov2"]
    dev = enc.mean.device

    def emb(x):
        return enc(x.to(dev)).cpu().numpy()
    batch = lambda x: torch.cat([x.unsqueeze(0)] + [t(x.unsqueeze(0)) for t in ts])  # noqa: E731
    Ec, Ea, Et = emb(batch(x_c)), emb(batch(x_a)), emb(x_t.unsqueeze(0))[0]
    cos_c, cos_a = Ec[1:] @ Ec[0], Ea[1:] @ Ea[0]
    # plane: u = source -> target direction, v = main direction of the remaining spread
    o = Ec[0]
    u = Et - o
    u /= np.linalg.norm(u)
    R = np.concatenate([Ec, Ea]) - o
    R = R - np.outer(R @ u, u)
    v = np.linalg.svd(R - R.mean(0), full_matrices=False)[2][0]
    P = lambda E: np.stack([(E - o) @ u, (E - o) @ v], 1)  # noqa: E731
    Pc, Pa, Pt = P(Ec), P(Ea), P(Et[None])[0]
    scale = Pt[0]  # target at x = 1
    Pc, Pa, Pt = Pc / scale, Pa / scale, Pt / scale
    if Pa[0, 1] < 0:
        Pc[:, 1], Pa[:, 1], Pt[1] = -Pc[:, 1], -Pa[:, 1], -Pt[1]

    # actual gate scores (secret seed) from the cache
    out = results_dir(cfg)
    S = {k: json.load(open(os.path.join(out, "scores", f"{k}.json"))) for k in ("calib", "clean", "mattack")}
    cal = {f: np.array(v) for f, v in S["calib"]["scores"]["v2"].items()}
    st = calib_stats(cal, pg["encoders"])
    tau = threshold_at_fpr(combine_scores(cal, "zmax", pg["encoders"], st), pg["fpr"])
    z = {}
    for k in ("clean", "mattack"):
        i = S[k]["names"].index(NAME)
        z[k] = {f: (S[k]["scores"]["v2"][f][i] - st[f][0]) / st[f][1] for f in pg["encoders"]}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"],
                         "font.size": 7.5, "pdf.fonttype": 42, "mathtext.fontset": "stix"})

    def style(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelcolor=INK, length=2, labelsize=6.5)

    # (b)
    fig, ax = plt.subplots(figsize=(1.95, 1.62))
    for P_, col, lab in ((Pc, C_CLEAN, "clean"), (Pa, C_ADV, "attacked")):
        for q in P_[1:]:
            ax.plot([P_[0, 0], q[0]], [P_[0, 1], q[1]], color=col, lw=0.4, alpha=0.45, zorder=1)
        ax.scatter(P_[1:, 0], P_[1:, 1], s=9, facecolor="none", edgecolor=col, lw=0.7, zorder=2)
        ax.scatter([P_[0, 0]], [P_[0, 1]], s=30, color=col, edgecolor="white", lw=0.6, zorder=3)
    ax.scatter([Pt[0]], [Pt[1]], s=34, marker="*", color=C_TGT, edgecolor="white", lw=0.4, zorder=3)
    ax.annotate("", Pa[0], xytext=Pc[0], arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=MUTED,
                lw=0.6, ls=(0, (2, 1.5)), shrinkA=4, shrinkB=5), zorder=0)
    mid = (Pc[0] + Pa[0]) / 2
    dvec = (Pa[0] - Pc[0]) / np.linalg.norm(Pa[0] - Pc[0])
    off = 0.075 * np.array([-dvec[1], dvec[0]])
    ax.text(mid[0] + off[0], mid[1] + off[1], r"attack $+\delta$", color=MUTED, fontsize=6.5, ha="center", va="bottom",
            rotation=np.degrees(np.arctan2(Pa[0, 1] - Pc[0, 1], Pa[0, 0] - Pc[0, 0])),
            transform_rotates_text=True, rotation_mode="anchor")
    ax.annotate(r"$f(x)$, $f(t_k(x))$: clean, stable", Pc[0], xytext=(7, -2.5), textcoords="offset points",
                color=INK, fontsize=6.5)
    ax.annotate(r"$f(x{+}\delta)$", Pa[0], xytext=(4, 4), textcoords="offset points", color=INK, fontsize=7)
    ax.annotate("target", Pt, xytext=(-6, 5), textcoords="offset points", color=INK, fontsize=7, ha="right")
    ax.annotate(r"$f(t_k(x{+}\delta))$" + "\nfall back toward\nthe source",
                Pa[1:][np.argmin(Pa[1:, 0])], xytext=(0.80, 0.40), textcoords="axes fraction",
                color=INK, fontsize=6.5, ha="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkB=2))
    ax.set_xlabel("toward the target embedding", color=INK, fontsize=7, labelpad=1)
    ax.set_ylabel("orthogonal spread", color=INK, fontsize=7, labelpad=1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlim(-0.08, 1.1)
    ax.set_ylim(min(Pc[:, 1].min(), 0) - 0.07, Pa[:, 1].max() + 0.06)
    ax.set_yticks([])
    ax.grid(color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    style(ax)
    fig.tight_layout(pad=0.15)
    fig.savefig(os.path.join(out_fig, "ov_panel_b.pdf"))
    fig.savefig(os.path.join(out_fig, "ov_panel_b.png"), dpi=250)
    plt.close(fig)

    # (c)
    fig, ax = plt.subplots(figsize=(1.45, 1.62))
    encs = list(pg["encoders"])
    names = {"dinov2": "DINOv2", "siglip": "SigLIP"}
    w = 0.36
    for j, (k, col, lab) in enumerate((("clean", C_CLEAN, "clean"), ("mattack", C_ADV, "attacked"))):
        vals = [z[k][f] for f in encs]
        xs = np.arange(len(encs)) + (j - 0.5) * (w + 0.04)
        ax.bar(xs, vals, width=w, color=col, edgecolor="white", lw=0.6, label=lab, zorder=2)
        for xx, vv in zip(xs, vals):
            if vv > 1.5:  # inside the bar, so it cannot collide with the threshold label
                ax.text(xx, vv - 0.25, f"{vv:.1f}", ha="center", va="top", fontsize=6, color="white")
            else:
                ax.text(xx, vv + (0.2 if vv >= 0 else -0.2), f"{vv:.1f}", ha="center",
                        va="bottom" if vv >= 0 else "top", fontsize=6.5, color=INK)
    ax.axhline(tau, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=3)
    ax.text(1.58, tau + 0.3, rf"$\tau$ = {tau:.2f}", ha="right", va="bottom", fontsize=6.5, color=INK)
    ax.axhline(0, color=MUTED, lw=0.5)
    ax.set_yticks([0, 4, 8, 12])
    ax.set_xticks(range(len(encs)))
    ax.set_xticklabels([names[f] for f in encs])
    ax.set_ylabel(r"$(s_f-\mu_f)/\sigma_f$", color=INK, fontsize=7, labelpad=1)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(min(-1.5, min(min(z[k].values()) for k in z) - 1), max(max(z[k].values()) for k in z) * 1.18)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", handlelength=1, handletextpad=0.3, borderaxespad=0.1)
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    style(ax)
    fig.tight_layout(pad=0.15)
    fig.savefig(os.path.join(out_fig, "ov_panel_c.pdf"))
    fig.savefig(os.path.join(out_fig, "ov_panel_c.png"), dpi=250)
    plt.close(fig)

    info = dict(name=NAME, illustration_seed=ILLU_SEED, K_illustration=K_ILLU,
                shown_thumbnails={k: repr(t) for k, t in shown.items()},
                dinov2_mean_cos_illustration=dict(clean=float(cos_c.mean()), attacked=float(cos_a.mean())),
                proj=dict(clean=Pc[0].tolist(), attacked=Pa[0].tolist(), target=Pt.tolist(),
                          attacked_copies_x=[float(a) for a in Pa[1:, 0]]),
                gate=dict(z=z, tau=float(tau), s={k: max(z[k].values()) for k in z}))
    json.dump(info, open(os.path.join(out, "fig_overview_data.json"), "w"), indent=1)
    print(json.dumps({k: info[k] for k in ("shown_thumbnails", "dinov2_mean_cos_illustration", "gate")}, indent=1))
    print("attacked copies x:", np.round(Pa[1:, 0], 2), "attacked x+delta:", np.round(Pa[0], 2), "clean copies spread",
          np.round(np.abs(Pc[1:] - Pc[0]).max(0), 3))


if __name__ == "__main__":
    main()
