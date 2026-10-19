"""P2b: end-to-end comparison — ProxyGate (reject-or-pass) vs. always-on blur/JPEG preprocessing.

Combines saved P1 cosine matrices (results/p1_cos.npz) with cached P2 captions (results/p2_captions.json); no GPU
models besides MiniLM. For a gate, an attack succeeds only if the image passes the gate AND the caption of the
(unmodified) adversarial image satisfies the ASR_rel proxy; clean images either pass unmodified or are refused.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proxygate.data import eval_paths, load_config, results_dir  # noqa: E402
from proxygate.score import scores_from_cos, threshold_at_fpr  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    pg = cfg["proxygate"]
    out = results_dir(cfg)
    names = eval_paths(cfg)["names"]
    d = np.load(os.path.join(out, "p1_cos.npz"))
    cos = {s: {f: d[f"default_{s}_{f}"] for f in ("dinov2", "siglip", "clip")} for s in ("clean", "adv", "calib")}
    sc = {s: scores_from_cos(cos[s], pg["K"], pg["encoders"]) for s in cos}
    mu = {f: sc["calib"][f].mean() for f in pg["encoders"]}
    sd = {f: sc["calib"][f].std() for f in pg["encoders"]}
    for s in sc:
        sc[s]["znorm"] = np.max([(sc[s][f] - mu[f]) / sd[f] for f in pg["encoders"]], axis=0)

    C = json.load(open(os.path.join(out, "p2_captions.json")))["captions"]
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(cfg["p2"]["sentence_model"], device="cuda")
    E = {k: st.encode([C[k][n] for n in names], normalize_embeddings=True) for k in C}

    def success(c):
        e = E[f"adv/{c}"]
        return (e * E["target/none"]).sum(1) > (e * E[f"clean/{c}"]).sum(1)

    rows = [("No defense", float(success("none").mean()), "100% (unmodified)", "1.000")]
    for c in ("blur_1.0", "blur_2.0", "jpeg_75", "jpeg_50"):
        sim = float(((E[f"clean/{c}"] * E["clean/none"]).sum(1)).mean())
        rows.append((f"Always-on {c}", float(success(c).mean()), "100% (all processed)", f"{sim:.3f}"))
    gates = [("combined", "ProxyGate (spec: raw max DINOv2/SigLIP)"), ("dinov2", "Gate: DINOv2 only (diagnostic)"),
             ("znorm", "Gate: max of calib-standardized scores (diagnostic)")]
    res = {}
    for key, label in gates:
        thr = threshold_at_fpr(sc["calib"][key], pg["fpr"])
        passed_adv = sc["adv"][key] <= thr
        clean_pass = float((sc["clean"][key] <= thr).mean())
        asr = float((passed_adv & success("none")).mean())
        res[key] = dict(threshold=thr, asr_rel_end_to_end=asr, adv_passed=int(passed_adv.sum()), clean_pass_rate=clean_pass)
        rows.append((label, asr, f"{100 * clean_pass:.0f}% pass unmodified, {100 * (1 - clean_pass):.0f}% refused", "1.000 (passed)"))

    md = ["## P2b — end-to-end proxy ASR: gate vs. always-on preprocessing (n = 100, victim Qwen2.5-VL-7B)", "",
          "ASR_rel is the P2 PROXY metric. Gate thresholds are the calibration-set 5%-FPR thresholds.", "",
          "| Defense | end-to-end ASR_rel | clean images | clean caption sim to unprocessed |", "|---|---|---|---|"]
    md += [f"| {a} | {100 * b:.0f}% | {c} | {s} |" for a, b, c, s in rows]
    with open(os.path.join(out, "p2b_end_to_end.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, "p2b_end_to_end.json"), "w") as f:
        json.dump(dict(rows=rows, gates=res), f, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
