"""Additional experiments (not pre-registered): perturbation budget and LLaVA-1.5-7B as a second victim.

Uses cached scores (m1_detect.py), descriptions (m2_caption.py; LLaVA in results/main/llava/), and judge calls.
  eps    : M-Attack at eps 4, 8 (core pairs) and 16 (main run, same core pairs): v2 detection vs. the clean
           core photos, Qwen judge ASR without the gate and through it.
  llava  : judge ASR without the gate and through gate v2 for M-Attack, FOA-Attack and A1 (lambda = 3e-4) on
           the core pairs; proxy ASR under always-on preprocessing.
Writes results/main/extra/extra_analysis.{md,json}.
"""
import hashlib
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from proxygate.data import load_config, load_manifest, results_dir  # noqa: E402
from proxygate.metrics import bootstrap  # noqa: E402
from proxygate.score import calib_stats, combine_scores, threshold_at_fpr  # noqa: E402


def boot(v, seed=0):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    d = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]
    return [float(v.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


def pct(b):
    return f"{100 * b[0]:.1f}% [{100 * b[1]:.0f}, {100 * b[2]:.0f}]"


def main():
    cfg = load_config(os.path.join(REPO, "configs", "main.yaml"))
    out, pg, jc, W = results_dir(cfg), cfg["proxygate"], cfg["judge"], cfg["paths"]["work_dir"]
    core = load_manifest(cfg)["core"]
    J = json.load(open(os.path.join(out, "judge_cache.json")))
    S = {f[:-5]: json.load(open(os.path.join(out, "scores", f))) for f in os.listdir(os.path.join(out, "scores"))}
    cal = {f: np.array(v) for f, v in S["calib"]["scores"]["v2"].items()}
    st = calib_stats(cal, pg["encoders"])

    def v2(key):
        return dict(zip(S[key]["names"], combine_scores({f: np.array(v) for f, v in S[key]["scores"]["v2"].items()},
                                                        "zmax", pg["encoders"], st)))
    s_cal = np.array(list(v2("calib").values()))
    thr = threshold_at_fpr(s_cal, pg["fpr"])
    clean = v2("clean")

    def judge(C, key, n):
        h = hashlib.sha256(json.dumps([jc["model"], C["target/none"][n], C[f"{key}/none"][n]]).encode()).hexdigest()
        return J[h]["score"] if h in J else None

    res = {"eps": {}, "llava": {}}
    Cq = json.load(open(os.path.join(out, "captions.json")))["captions"]
    for eps, key in ((4, "mattack_eps4"), (8, "mattack_eps8"), (16, "mattack")):
        if key not in S:
            continue
        sv = v2(key)
        ns = [n for n in core if n in sv]
        det = bootstrap(np.array([clean[n] for n in ns]), np.array([sv[n] for n in ns]), s_cal, pg["fpr"], 1000, 0.95, 0)
        r = dict(n=len(ns), auroc=[det["auroc"], *det["auroc_ci"]], tpr=[det["tpr"], *det["tpr_ci"]])
        js = [judge(Cq, key, n) for n in ns]
        if all(v is not None for v in js):
            succ = np.array(js) >= jc["threshold"]
            r.update(asr=boot(succ), asr_through_v2=boot(succ & np.array([sv[n] <= thr for n in ns])))
        st_path = os.path.join(W, "data", "main", f"adv_{key}", "collect_stats.json")
        if os.path.exists(st_path):
            r["linf_max_255"] = json.load(open(st_path))["linf_max"]
        res["eps"][str(eps)] = r

    lpath = os.path.join(out, "llava", "captions.json")
    if os.path.exists(lpath):
        Cl = json.load(open(lpath))["captions"]
        for key in ("mattack", "foa", "a1_core_lam0.0003"):
            if f"{key}/none" not in Cl:
                continue
            sv = v2(key)
            js = [judge(Cl, key, n) for n in core]
            if any(v is None for v in js):
                continue
            succ = np.array(js) >= jc["threshold"]
            res["llava"][key] = dict(asr=boot(succ), asr_through_v2=boot(succ & np.array([sv[n] <= thr for n in core])))
        fl = [judge(Cl, "clean", n) for n in core]
        if all(v is not None for v in fl):
            res["llava"]["clean_floor"] = dict(asr=boot(np.array(fl) >= jc["threshold"]))
        m3 = os.path.join(out, "llava", "m3_end_to_end.json")
        if os.path.exists(m3):
            res["llava"]["proxy"] = json.load(open(m3))["proxy"]

    xdir = os.path.join(out, "extra")
    os.makedirs(xdir, exist_ok=True)
    json.dump(res, open(os.path.join(xdir, "extra_analysis.json"), "w"), indent=1)
    md = ["## Additional experiments (not pre-registered)", "", "**M-Attack at smaller budgets (core pairs, Qwen victim, judge)**", "",
          "| eps | n | L_inf max | AUROC (v2) | TPR (v2) | ASR no defense | ASR through v2 |", "|---|---|---|---|---|---|---|"]
    for e, r in res["eps"].items():
        md.append(f"| {e}/255 | {r['n']} | {r.get('linf_max_255', '—')} | {r['auroc'][0]:.3f} [{r['auroc'][1]:.3f}, {r['auroc'][2]:.3f}] | "
                  f"{r['tpr'][0]:.2f} [{r['tpr'][1]:.2f}, {r['tpr'][2]:.2f}] | {pct(r['asr']) if 'asr' in r else '—'} | "
                  f"{pct(r['asr_through_v2']) if 'asr_through_v2' in r else '—'} |")
    if res["llava"]:
        md += ["", "**LLaVA-1.5-7B as the victim (core pairs, judge)**", "", "| Images | ASR no defense | ASR through v2 |", "|---|---|---|"]
        for k, r in res["llava"].items():
            if k == "proxy":
                continue
            md.append(f"| {k} | {pct(r['asr'])} | {pct(r['asr_through_v2']) if 'asr_through_v2' in r else '—'} |")
        if "proxy" in res["llava"]:
            md += ["", "LLaVA, proxy ASR_rel on the core pairs under each defense:", ""]
            for a, r in res["llava"]["proxy"].items():
                md.append(f"- {a}: " + "; ".join(f"{k} {100 * v[0]:.1f}%" for k, v in r["asr"].items()))
    open(os.path.join(xdir, "extra_analysis.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
