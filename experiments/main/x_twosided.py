"""Post hoc (not pre-registered): a two-sided gate that also refuses abnormally *stable* images
(s below the 2.5th calibration percentile, above the 97.5th; nominal 5% FPR), from cached v2 scores.
Writes results/main/extra/twosided.{md,json}."""
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from proxygate.data import load_config, results_dir  # noqa: E402
from proxygate.score import calib_stats, combine_scores  # noqa: E402


def main():
    cfg = load_config(os.path.join(REPO, "configs", "main.yaml"))
    pg, out = cfg["proxygate"], results_dir(cfg)
    S = {f[:-5]: json.load(open(os.path.join(out, "scores", f))) for f in os.listdir(os.path.join(out, "scores"))}
    st = calib_stats({f: np.array(v) for f, v in S["calib"]["scores"]["v2"].items()}, pg["encoders"])

    def v2(k):
        return combine_scores({f: np.array(v) for f, v in S[k]["scores"]["v2"].items()}, "zmax", pg["encoders"], st)
    cal = v2("calib")
    tau, lo, hi = np.quantile(cal, 0.95), np.quantile(cal, 0.025), np.quantile(cal, 0.975)
    res = dict(tau_one_sided=float(tau), lo=float(lo), hi=float(hi), sets={})
    for k in ["clean", "mattack", "foa", "a1_core_lam0.0003", "a1_core_lam0.001", "a1_core_lam0.003"]:
        s = v2(k)
        res["sets"][k] = dict(n=len(s), median=float(np.median(s)), refused_one_sided=float(np.mean(s > tau)),
                              refused_two_sided=float(np.mean((s > hi) | (s < lo))))
    xdir = os.path.join(out, "extra")
    json.dump(res, open(os.path.join(xdir, "twosided.json"), "w"), indent=1)
    md = ["## Post hoc: two-sided gate (refuse s < 2.5th or > 97.5th calibration percentile)", "",
          f"thresholds: one-sided tau {tau:.3f}; two-sided [{lo:.3f}, {hi:.3f}]", "",
          "| set | n | median s | refused, one-sided | refused, two-sided |", "|---|---|---|---|---|"]
    for k, r in res["sets"].items():
        md.append(f"| {k} | {r['n']} | {r['median']:.2f} | {100 * r['refused_one_sided']:.1f}% | {100 * r['refused_two_sided']:.1f}% |")
    open(os.path.join(xdir, "twosided.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
