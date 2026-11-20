"""Main evaluation, detection: score every image set with the frozen gates and report AUROC / TPR.

Gates (all with the private seed, K = 8, threshold = 95th percentile of the 300 calibration scores):
  v2      zmax of DINOv2/SigLIP, family {blur, resize, JPEG}           (primary, results/main/FROZEN.md)
  v1      max of raw DINOv2/SigLIP, pilot family (+ noise, jitter)     (pilot specification)
  dinov2 / siglip   single encoders, v2 family                         (diagnostics)

Sets: calib, clean (500 test photos), noise (clean + U[-16,16]/255, a control), every A0 attack in
paths.adv_dirs, and every data/main/adv_a1_* folder (scored against the clean images of the same pairs).
Per-image scores are cached in results/main/scores/<set>.json (scores only; no seed or transform
parameters), so re-running only scores new sets.
"""
import argparse
import copy
import glob
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from proxygate.data import load_config, load_images, load_manifest, results_dir  # noqa: E402
from proxygate.encoders import load_encoders  # noqa: E402
from proxygate.metrics import bootstrap  # noqa: E402
from proxygate.score import calib_stats, combine_scores, cosine_matrix  # noqa: E402
from proxygate.transforms import BASE_FAMILY, sample_transforms  # noqa: E402

GATES = {  # name: (family key, combine mode)
    "v2": ("v2", "zmax"),
    "v1": ("v1", "max_raw"),
    "dinov2": ("v2", "dinov2"),
    "siglip": ("v2", "siglip"),
}
LABEL = {"v2": "**v2 (primary): zmax, blur/resize/JPEG**", "v1": "v1 (pilot spec): raw max, 5-op family",
         "dinov2": "DINOv2 only (v2 family)", "siglip": "SigLIP only (v2 family)"}


def image_sets(cfg):
    """{set name: (names, image paths)}; calib/clean/noise first, then attacks."""
    p, m = cfg["paths"], load_manifest(cfg)
    names = [r["name"] for r in m["pairs"]]
    sets = {"calib": (m["calib"], [os.path.join(p["calib_dir"], n) for n in m["calib"]]),
            "clean": (names, [os.path.join(p["clean_dir"], n) for n in names])}
    adv = dict(p["adv_dirs"])
    for d in [d for pat in ("adv_a1_*", "adv_mattack_eps*")
              for d in sorted(glob.glob(os.path.join(p["work_dir"], "data", "main", pat)))]:
        adv[os.path.basename(d)[len("adv_"):]] = d
    for k, d in adv.items():
        have = [n for n in names if os.path.exists(os.path.join(d, n))]
        if have:
            sets[k] = (have, [os.path.join(d, n) for n in have])
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "main.yaml"))
    ap.add_argument("--min-n", type=int, default=20, help="skip attack sets with fewer images (still running)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    assert not cfg["proxygate"]["seed_is_public"], "main evaluation must use the private seed"
    pg, ev = cfg["proxygate"], cfg["eval"]
    out = results_dir(cfg)
    sdir = os.path.join(out, "scores")
    os.makedirs(sdir, exist_ok=True)

    fam = {"v2": dict(pg["transforms"]), "v1": dict(pg["transforms"], family=list(BASE_FAMILY))}
    tsets = {k: sample_transforms(pg["K"], pg["secret_seed"], c) for k, c in fam.items()}
    sets = image_sets(cfg)
    encoders = None

    def score(key, imgs):
        nonlocal encoders
        encoders = encoders or load_encoders(pg["encoders"], cfg)
        return {fk: {f: (1.0 - cosine_matrix(e, imgs, ts, pg["batch_size"]).mean(1)).tolist()
                     for f, e in encoders.items()} for fk, ts in tsets.items()}

    S = {}
    for key, (names, paths) in list(sets.items()) + [("noise", sets["clean"])]:
        path = os.path.join(sdir, f"{key}.json")
        cached = json.load(open(path)) if os.path.exists(path) else None
        if cached and cached["names"] == names:
            S[key] = cached
            continue
        if key not in ("calib", "clean", "noise") and len(names) < args.min_n:
            continue
        imgs = load_images(paths)
        if key == "noise":  # control: budget-matched uniform noise, quantized like a saved PNG
            g = torch.Generator().manual_seed(12345)
            imgs = ((imgs + (torch.rand(imgs.shape, generator=g) * 2 - 1) * 16 / 255).clamp(0, 1) * 255).round() / 255
        S[key] = dict(names=names, scores=score(key, imgs))
        with open(path, "w") as f:
            json.dump(S[key], f)
        print(f"scored {key}: n = {len(names)}", flush=True)

    def gate_scores(gate, key):
        fk, mode = GATES[gate]
        cal = {f: np.array(v) for f, v in S["calib"]["scores"][fk].items()}
        st = calib_stats(cal, pg["encoders"])
        per = {f: np.array(v) for f, v in S[key]["scores"][fk].items()}
        return combine_scores(per, mode, pg["encoders"], st)

    clean_idx = {n: i for i, n in enumerate(S["clean"]["names"])}
    attack_keys = [k for k in S if k not in ("calib", "clean")]
    res = {}
    for gate in GATES:
        s_cal, s_clean = gate_scores(gate, "calib"), gate_scores(gate, "clean")
        res[gate] = {}
        for k in attack_keys:
            idx = [clean_idx[n] for n in S[k]["names"]]
            res[gate][k] = bootstrap(s_clean[idx], gate_scores(gate, k), s_cal, pg["fpr"], ev["n_bootstrap"],
                                     ev["ci"], ev["bootstrap_seed"])
            res[gate][k]["n"] = len(idx)
        res[gate]["clean_fpr_500"] = float(np.mean(s_clean > res[gate][attack_keys[0]]["threshold"]))

    def f(m):
        return (f"{m['auroc']:.3f} [{m['auroc_ci'][0]:.3f}, {m['auroc_ci'][1]:.3f}] | "
                f"{m['tpr']:.2f} [{m['tpr_ci'][0]:.2f}, {m['tpr_ci'][1]:.2f}] | {m['fpr_eval']:.2f}")

    md = [f"## Main evaluation — detection (private seed, K = {pg['K']}, n_calib = {len(S['calib']['names'])}, "
          f"bootstrap = {ev['n_bootstrap']})", "",
          "TPR is measured at the calibration-set 5%-FPR threshold; realized FPR is on the clean test photos of "
          "the same pairs.", ""]
    for k in attack_keys:
        md += [f"**{k}** (n = {res['v2'][k]['n']} pairs)", "",
               "| Gate | AUROC [95% CI] | TPR [95% CI] | realized FPR |", "|---|---|---|---|"]
        md += [f"| {LABEL[g]} | {f(res[g][k])} |" for g in GATES]
        md.append("")
    md += ["**Realized FPR on all 500 clean test photos:** " +
           ", ".join(f"{g} {100 * res[g]['clean_fpr_500']:.1f}%" for g in GATES)]
    with open(os.path.join(out, "m1_detect.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    with open(os.path.join(out, "m1_detect.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
