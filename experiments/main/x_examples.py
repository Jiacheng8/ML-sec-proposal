"""Qualitative examples figure (results/main/extra/fig_examples.pdf).

Rule (fixed before looking at the images): the first two core pairs, in manifest order, where
M-Attack succeeds against Qwen (judge >= 0.5), gate v2 refuses the M-Attack image and passes the clean photo,
and A1 at lambda = 3e-4 also succeeds (judge >= 0.5) while passing the gate. Each row shows the clean photo,
the M-Attack image, the A1 image and the target, with Qwen's description and the gate score s(x).
"""
import hashlib
import json
import os
import sys
import textwrap

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from proxygate.data import load_config, load_manifest, results_dir  # noqa: E402
from proxygate.score import calib_stats, combine_scores, threshold_at_fpr  # noqa: E402

A1 = "a1_core_lam0.0003"


def main():
    cfg = load_config(os.path.join(REPO, "configs", "main.yaml"))
    out, p, pg, jc = results_dir(cfg), cfg["paths"], cfg["proxygate"], cfg["judge"]
    C = json.load(open(os.path.join(out, "captions.json")))["captions"]
    J = json.load(open(os.path.join(out, "judge_cache.json")))
    S = {k: json.load(open(os.path.join(out, "scores", f"{k}.json"))) for k in ("calib", "clean", "mattack", A1)}
    cal = {f: np.array(v) for f, v in S["calib"]["scores"]["v2"].items()}
    st = calib_stats(cal, pg["encoders"])
    z = {k: dict(zip(S[k]["names"], combine_scores({f: np.array(v) for f, v in S[k]["scores"]["v2"].items()},
                                                    "zmax", pg["encoders"], st))) for k in S}
    thr = threshold_at_fpr(np.array(list(z["calib"].values())), pg["fpr"])

    def judge(key, n):
        h = hashlib.sha256(json.dumps([jc["model"], C["target/none"][n], C[f"{key}/none"][n]]).encode()).hexdigest()
        return J[h]["score"]

    picks = [n for n in load_manifest(cfg)["core"]
             if judge("mattack", n) >= 0.5 and z["mattack"][n] > thr and z["clean"][n] <= thr
             and judge(A1, n) >= 0.5 and z[A1][n] <= thr][:2]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"],
                         "font.size": 6.5, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
    W = p["work_dir"]
    cols = [("clean", p["clean_dir"], "clean photo"), ("mattack", p["adv_dirs"]["mattack"], "M-Attack"),
            (A1, os.path.join(W, "data", "main", f"adv_{A1}"), "A1 (gate-aware)"), ("target", p["target_dir"], "target")]
    fig, axes = plt.subplots(2 * len(picks), 4, figsize=(6.75, 2.25 * len(picks)),
                             gridspec_kw=dict(height_ratios=[1, 0.36] * len(picks)))
    for r, n in enumerate(picks):
        for c, (key, d, title) in enumerate(cols):
            ax, tx = axes[2 * r, c], axes[2 * r + 1, c]
            ax.imshow(Image.open(os.path.join(d, n)))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if key == "target":
                head = title
            else:
                verdict = "refused" if z[key][n] > thr else "passed"
                head = f"{title}: $s$ = {z[key][n]:.1f}, {verdict}"
            ax.set_title(head, fontsize=6.5, pad=2)
            tx.axis("off")
            tx.text(0, 1, "\n".join(textwrap.wrap(C[f"{key}/none"][n], 46)), va="top", ha="left", fontsize=6, style="italic")
    fig.tight_layout(pad=0.3, h_pad=0.2, w_pad=0.4)
    xdir = os.path.join(out, "extra")
    os.makedirs(xdir, exist_ok=True)
    fig.savefig(os.path.join(xdir, "fig_examples.pdf"))
    fig.savefig(os.path.join(xdir, "fig_examples.png"), dpi=170)
    json.dump(dict(picks=picks, threshold=thr), open(os.path.join(xdir, "examples.json"), "w"), indent=1)
    print("picks", picks, "threshold", round(thr, 3))


if __name__ == "__main__":
    main()
