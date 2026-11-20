"""Additional, post hoc (not pre-registered): ablations of the gate on the fresh split.

Private seed, threshold = 95th percentile of the 300 calibration photos, 500 clean vs. 500 attacked photos
(M-Attack, FOA-Attack), paired bootstrap as in the main evaluation.
  (a) K in {1, 2, 4, 8, 16}: first K draws of a K = 16 draw from the v2 family (K = 8 is gate v2 itself)
  (b) transform type: v2 family restricted to blur, resize or JPEG only (K = 8 each)
  (c) encoders: DINOv2, SigLIP, CLIP B/16 (one of the attack's surrogates), and combinations
Writes results/main/extra/ablation.{md,json}; no seed or transform parameters are written.
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from proxygate.data import load_config, load_images, load_manifest, results_dir  # noqa: E402
from proxygate.encoders import load_encoders  # noqa: E402
from proxygate.metrics import bootstrap  # noqa: E402
from proxygate.score import calib_stats, combine_scores, cosine_matrix  # noqa: E402
from proxygate.transforms import sample_transforms  # noqa: E402

ENC = ["dinov2", "siglip", "clip"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "main.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    assert not cfg["proxygate"]["seed_is_public"]
    pg, ev, p = cfg["proxygate"], cfg["eval"], cfg["paths"]
    m = load_manifest(cfg)
    names = [r["name"] for r in m["pairs"]]
    paths = {"calib": [os.path.join(p["calib_dir"], n) for n in m["calib"]],
             "clean": [os.path.join(p["clean_dir"], n) for n in names],
             **{a: [os.path.join(d, n) for n in names] for a, d in p["adv_dirs"].items()}}
    attacks = list(p["adv_dirs"])
    tsets = {"mixed16": sample_transforms(16, pg["secret_seed"], dict(pg["transforms"]))}
    for kind in ("blur", "resize", "jpeg"):
        tsets[kind] = sample_transforms(8, pg["secret_seed"], dict(pg["transforms"], family=[kind]))
    encs = load_encoders(ENC, cfg)
    cos = {}  # cos[tset][set][enc] -> [N, K]
    for key, ps in paths.items():
        x = load_images(ps)
        for t, ts in tsets.items():
            cos.setdefault(t, {})[key] = {f: cosine_matrix(e, x, ts, pg["batch_size"]) for f, e in encs.items()}
        print("scored", key, flush=True)

    def evaluate(tset, K, encoders, mode):
        per = {s: {f: 1 - cos[tset][s][f][:, :K].mean(1) for f in encoders} for s in paths}
        st = calib_stats(per["calib"], encoders)
        sc = {s: combine_scores(per[s], mode, encoders, st) for s in paths}
        out = {}
        for a in attacks:
            r = bootstrap(sc["clean"], sc[a], sc["calib"], pg["fpr"], ev["n_bootstrap"], ev["ci"], ev["bootstrap_seed"])
            out[a] = {k: r[k] for k in ("auroc", "auroc_ci", "tpr", "tpr_ci", "fpr_eval")}
        return out

    D, S_ = ["dinov2", "siglip"], "zmax"
    res = dict(
        K={str(k): evaluate("mixed16", k, D, S_) for k in (1, 2, 4, 8, 16)},
        transform={**{f"{k} only": evaluate(k, 8, D, S_) for k in ("blur", "resize", "jpeg")},
                   "blur + resize + JPEG (v2)": evaluate("mixed16", 8, D, S_)},
        encoder={"DINOv2": evaluate("mixed16", 8, ["dinov2"], "dinov2"),
                 "SigLIP": evaluate("mixed16", 8, ["siglip"], "siglip"),
                 "CLIP B/16 (attack surrogate)": evaluate("mixed16", 8, ["clip"], "clip"),
                 "raw max(DINOv2, SigLIP)": evaluate("mixed16", 8, D, "max_raw"),
                 "std. max(DINOv2, SigLIP) (v2)": evaluate("mixed16", 8, D, S_),
                 "std. max(DINOv2, SigLIP, CLIP)": evaluate("mixed16", 8, ENC, S_)})
    xdir = os.path.join(results_dir(cfg), "extra")
    os.makedirs(xdir, exist_ok=True)
    with open(os.path.join(xdir, "ablation.json"), "w") as f:
        json.dump(res, f, indent=1)
    md = ["## Additional, post hoc ablations on the fresh split (not pre-registered)", "",
          "AUROC and TPR at the calibration 5%-FPR threshold; 500 clean vs. 500 attacked photos; private seed.", ""]
    for part, title in (("K", "Number of transformations K (v2 family, std. max of DINOv2/SigLIP)"),
                        ("transform", "Transformation type (K = 8, std. max of DINOv2/SigLIP)"),
                        ("encoder", "Encoders (v2 family, K = 8)")):
        md += [f"**{title}**", "", "| Variant | " + " | ".join(f"{a} AUROC | {a} TPR" for a in attacks) + " |",
               "|---|" + "---|---|" * len(attacks)]
        for k, r in res[part].items():
            md.append(f"| {k} | " + " | ".join(f"{r[a]['auroc']:.3f} [{r[a]['auroc_ci'][0]:.3f}, {r[a]['auroc_ci'][1]:.3f}] | "
                                              f"{r[a]['tpr']:.2f}" for a in attacks) + " |")
        md.append("")
    with open(os.path.join(xdir, "ablation.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
