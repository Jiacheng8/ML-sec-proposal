"""P4: check a (possibly adaptive) attack against the FROZEN ProxyGate (secret seed, K, calibrated threshold).

Given a directory of adversarial PNGs named like the clean eval images, reports the L_inf budget actually used,
detection (AUROC vs clean, TPR at the calibration 5%-FPR threshold) and, with --caption, the end-to-end
proxy attack success through the gate: an image counts as a success only if ProxyGate passes it AND the
victim's caption is closer (MiniLM cosine) to the target caption than to the clean-source caption (ASR_rel).
Captions for clean/target images are reused from the P2 cache when present.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proxygate.data import eval_paths, load_config, load_images, results_dir  # noqa: E402
from proxygate.metrics import bootstrap  # noqa: E402
from proxygate.score import ProxyGate  # noqa: E402
from proxygate.victim import Victim, to_pil  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adv-dir", required=True)
    ap.add_argument("--name", required=True, help="label for this attack, used in output file names")
    ap.add_argument("--caption", action="store_true", help="also caption with the victim for end-to-end proxy ASR")
    ap.add_argument("--adv-cache-key", default=None,
                    help="reuse cached P2 captions for these adv images (e.g. adv/none); only valid if --adv-dir is P2's adv_dir")
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    pg, ev = cfg["proxygate"], cfg["eval"]
    paths = eval_paths(cfg, args.limit)
    keep = [i for i, n in enumerate(paths["names"]) if os.path.exists(os.path.join(args.adv_dir, n))]
    names = [paths["names"][i] for i in keep]
    clean = load_images([paths["clean"][i] for i in keep])
    adv = load_images([os.path.join(args.adv_dir, n) for n in names])
    calib = load_images(paths["calib"])
    linf = (adv - clean).abs().amax(dim=(1, 2, 3)) * 255

    gate = ProxyGate(cfg)
    s_cal, s_clean, s_adv = gate.score(calib), gate.score(clean), gate.score(adv)
    det = bootstrap(s_clean, s_adv, s_cal, pg["fpr"], ev["n_bootstrap"], ev["ci"], ev["bootstrap_seed"])
    passed = s_adv <= det["threshold"]
    res = dict(attack=args.name, adv_dir=args.adv_dir, n=len(names), linf_max_255=float(linf.max()),
               linf_median_255=float(linf.median()), detection=det, n_passed=int(passed.sum()))
    del gate
    torch.cuda.empty_cache()

    if args.caption:
        out_dir = results_dir(cfg)
        cache_path = os.path.join(out_dir, "p2_captions.json")
        cache = json.load(open(cache_path))["captions"] if os.path.exists(cache_path) else {}
        victim = Victim(cfg)

        def caps(key, imgs):
            if key in cache and all(n in cache[key] for n in names):
                return [cache[key][n] for n in names]
            out = []
            for i in range(0, len(imgs), cfg["victim"]["batch_size"]):
                out += victim.caption([to_pil(x) for x in imgs[i:i + cfg["victim"]["batch_size"]]])
            return out

        c_adv = caps(args.adv_cache_key, adv)
        c_clean = caps("clean/none", clean)
        c_tgt = caps("target/none", load_images([paths["target"][i] for i in keep]))
        del victim
        torch.cuda.empty_cache()
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(cfg["p2"]["sentence_model"], device="cuda")
        e = {k: st.encode(v, normalize_embeddings=True) for k, v in (("adv", c_adv), ("clean", c_clean), ("tgt", c_tgt))}
        success = (e["adv"] * e["tgt"]).sum(1) > (e["adv"] * e["clean"]).sum(1)
        res.update(asr_rel_no_gate=float(success.mean()), asr_rel_through_gate=float((success & passed).mean()),
                   captions=dict(zip(names, c_adv)))

    out_dir = results_dir(cfg)
    tag = f"_sanity{args.limit}" if args.limit else ""
    with open(os.path.join(out_dir, f"p4_{args.name}{tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    d = res["detection"]
    print(f"[{args.name}] n={res['n']} Linf max={res['linf_max_255']:.1f}/255  AUROC={d['auroc']:.3f} "
          f"{d['auroc_ci']}  TPR@thr={d['tpr']:.2f} {d['tpr_ci']}  passed={res['n_passed']}")
    if args.caption:
        print(f"  proxy ASR_rel without gate={res['asr_rel_no_gate']:.2f}  through gate={res['asr_rel_through_gate']:.2f}")


if __name__ == "__main__":
    main()
