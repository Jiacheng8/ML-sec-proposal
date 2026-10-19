"""P2: strength of the zero-cost blur/JPEG input-preprocessing baseline against M-Attack, on a local victim LVLM.

No GPT-4o key is available, so attack success uses PROXY metrics (all labelled as such):
  * sim_tgt  : MiniLM cosine between the victim's caption of the (processed) adversarial image and its caption
               of the unprocessed target image.
  * ASR_rel  : fraction of images whose adversarial caption is closer (MiniLM cosine) to the target caption than
               to the caption of the identically processed clean source image.
  * KMR-lite : fraction of images whose adversarial caption contains >= {25,50,100}% of the target's labelled
               keywords by stemmed string match (no synonyms; stricter than M-Attack's GPT-4o keyword matching).
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
import torch
import torchvision.transforms.functional as TF

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proxygate.data import eval_paths, load_config, load_images, results_dir  # noqa: E402
from proxygate.transforms import jpeg_roundtrip  # noqa: E402
from proxygate.victim import Victim, to_pil  # noqa: E402


def conditions(cfg):
    c = {"none": lambda x: x}
    for s in cfg["p2"]["blur_sigmas"]:
        k = 2 * math.ceil(3 * s) + 1
        c[f"blur_{s}"] = lambda x, s=s, k=k: TF.gaussian_blur(x, [k, k], [s, s])
    for q in cfg["p2"]["jpeg_qualities"]:
        c[f"jpeg_{q}"] = lambda x, q=q: jpeg_roundtrip(x, q)
    return c


def stem(w):
    for suf in ("ing", "ers", "er", "es", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    return w[:-1] if w.endswith("e") and len(w) > 3 else w


def kw_fraction(caption, keywords):
    stems = {stem(w) for w in re.findall(r"[a-z]+", caption.lower())}
    hits = [all(stem(t) in stems for t in re.findall(r"[a-z]+", k.lower())) for k in keywords]
    return float(np.mean(hits)) if hits else 0.0


def boot_mean(v, n=1000, seed=0, ci=0.95):
    rng = np.random.default_rng(seed)
    v = np.asarray(v, dtype=float)
    draws = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    a = (1 - ci) / 2
    return float(v.mean()), [float(np.quantile(draws, a)), float(np.quantile(draws, 1 - a))]


def fm(m, ci, pct=False):
    if pct:
        return f"{100 * m:.0f}% [{100 * ci[0]:.0f}, {100 * ci[1]:.0f}]"
    return f"{m:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = results_dir(cfg)
    tag = f"_sanity{args.limit}" if args.limit else ""
    cap_path = os.path.join(out_dir, f"p2_captions{tag}.json")

    paths = eval_paths(cfg, args.limit)
    names = paths["names"]
    conds = conditions(cfg)
    caps = json.load(open(cap_path)) if os.path.exists(cap_path) else {"captions": {}}
    todo = [("target", "none")] + [(s, c) for s in ("clean", "adv") for c in conds]
    todo = [(s, c) for s, c in todo if any(n not in caps["captions"].get(f"{s}/{c}", {}) for n in names)]

    if todo:
        victim = Victim(cfg)
        caps.update(model=victim.name, prompt=cfg["victim"]["prompt"], decoding="greedy",
                    max_new_tokens=cfg["victim"]["max_new_tokens"])
        imgs = {s: load_images(paths[s]) for s in ("target", "clean", "adv")}
        bs = cfg["victim"]["batch_size"]
        for split, c in todo:
            x = conds[c](imgs[split].cuda()).clamp(0, 1)
            pil = [to_pil(xi) for xi in x]
            out = []
            for i in range(0, len(pil), bs):
                out += victim.caption(pil[i:i + bs])
            caps["captions"][f"{split}/{c}"] = dict(zip(names, out))
            print(f"{split}/{c}: {out[0]!r}", flush=True)
            with open(cap_path, "w") as f:
                json.dump(caps, f, indent=1)
        del victim
        torch.cuda.empty_cache()

    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(cfg["p2"]["sentence_model"], device="cuda")
    C = caps["captions"]

    def emb(key):
        return st.encode([C[key][n] for n in names], normalize_embeddings=True, convert_to_numpy=True)

    E = {k: emb(k) for k in C}
    tgt = E["target/none"]
    kws = paths["keywords"]
    nb, seed = cfg["eval"]["n_bootstrap"], cfg["eval"]["bootstrap_seed"]

    def attack_metrics(split, c):
        e, src = E[f"{split}/{c}"], E[f"clean/{c}"]
        sim_tgt = (e * tgt).sum(1)
        sim_src = (e * src).sum(1)
        kf = np.array([kw_fraction(C[f"{split}/{c}"][n], k) for n, k in zip(names, kws)])
        return dict(sim_tgt=boot_mean(sim_tgt, nb, seed), asr_rel=boot_mean(sim_tgt > sim_src, nb, seed),
                    kmr_a=boot_mean(kf >= 0.25, nb, seed), kmr_b=boot_mean(kf >= 0.5, nb, seed),
                    kmr_c=boot_mean(kf >= 1.0, nb, seed))

    res = {"attack": {c: attack_metrics("adv", c) for c in conds}, "clean_degradation": {}}
    # Reference floor: unattacked clean images vs. the target (ASR_rel is trivially 0 there, so only sim/KMR).
    res["clean_vs_target_floor"] = {k: v for k, v in attack_metrics("clean", "none").items() if k != "asr_rel"}
    for c in conds:
        sim = (E[f"clean/{c}"] * E["clean/none"]).sum(1)
        same = [C[f"clean/{c}"][n] == C["clean/none"][n] for n in names]
        res["clean_degradation"][c] = dict(sim_to_unprocessed=boot_mean(sim, nb, seed), identical=boot_mean(same, nb, seed))

    md = [f"## P2 results — victim `{caps['model']}`, prompt \"{caps['prompt']}\", greedy, n = {len(names)}", "",
          "All attack-success numbers are **PROXY metrics** (no GPT-4o key): MiniLM-L6 sentence cosine and stemmed "
          "string keyword matching. They are not comparable to M-Attack's GPT-4o KMR/ASR numbers.", "",
          "**Attack success on M-Attack images (95% bootstrap CI)**", "",
          "| Defense | sim(adv cap, target cap) | ASR_rel (closer to target than to source) | KMR-lite_a (≥25%) | KMR-lite_b (≥50%) | KMR-lite_c (100%) |",
          "|---|---|---|---|---|---|"]
    for c, m in res["attack"].items():
        md.append(f"| {c} | {fm(*m['sim_tgt'])} | {fm(*m['asr_rel'], pct=True)} | {fm(*m['kmr_a'], pct=True)} | "
                  f"{fm(*m['kmr_b'], pct=True)} | {fm(*m['kmr_c'], pct=True)} |")
    f0 = res["clean_vs_target_floor"]
    md.append(f"| *floor: clean image, no attack* | {fm(*f0['sim_tgt'])} | — | {fm(*f0['kmr_a'], pct=True)} | "
              f"{fm(*f0['kmr_b'], pct=True)} | {fm(*f0['kmr_c'], pct=True)} |")
    md += ["", "**Clean degradation from the same preprocessing (clean images)**", "",
           "| Preprocessing | (a) sim(caption processed, caption unprocessed) | identical caption |", "|---|---|---|"]
    for c, m in res["clean_degradation"].items():
        md.append(f"| {c} | {fm(*m['sim_to_unprocessed'])} | {fm(*m['identical'], pct=True)} |")
    with open(os.path.join(out_dir, f"p2_results{tag}.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out_dir, f"p2_results{tag}.json"), "w") as f:
        json.dump(dict(model=caps["model"], n=len(names), **res), f, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
