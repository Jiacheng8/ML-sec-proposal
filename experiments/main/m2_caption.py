"""Main evaluation: victim descriptions (Qwen2.5-VL-7B-Instruct, greedy, "Describe this image in one sentence.").

Sets and conditions:
  target / none
  clean, every A0 attack (paths.adv_dirs) / none + every always-on preprocessing (p2 blur sigmas, JPEG qualities)
  every adv_a1_* set / none   (the gate passes images unmodified, so only the unprocessed description matters)
Descriptions are cached in results/main/captions.json keyed "<set>/<condition>" -> {pair name: text}; only
missing ones are generated, so the script can be re-run while attacks are still producing images.
"""
import argparse
import glob
import json
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "experiments"))
from p2_blur_baseline import conditions  # noqa: E402
from proxygate.data import load_config, load_images, load_manifest, results_dir  # noqa: E402
from proxygate.victim import Victim, to_pil  # noqa: E402


def caption_jobs(cfg):
    p, m = cfg["paths"], load_manifest(cfg)
    names = [r["name"] for r in m["pairs"]]
    conds = list(conditions(cfg))
    dirs = {"target": p["target_dir"], "clean": p["clean_dir"], **p["adv_dirs"]}
    extra = [d for pat in ("adv_a1_*", "adv_mattack_eps*") for d in sorted(glob.glob(os.path.join(p["work_dir"], "data", "main", pat)))]
    a1 = {os.path.basename(d)[len("adv_"):]: d for d in extra}  # sets described only unprocessed
    jobs = [("target", "none")] + [(s, c) for s in ["clean", *p["adv_dirs"]] for c in conds] + [(s, "none") for s in a1]
    dirs.update(a1)
    return names, dirs, jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "main.yaml"))
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these sets")
    ap.add_argument("--core", action="store_true", help="only the core pairs")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = results_dir(cfg)
    cap_path = os.path.join(out, "captions.json")
    caps = json.load(open(cap_path)) if os.path.exists(cap_path) else {"captions": {}}
    names, dirs, jobs = caption_jobs(cfg)
    if args.core:
        core = set(load_manifest(cfg)["core"])
        names = [n for n in names if n in core]
    conds = conditions(cfg)
    if args.only:
        jobs = [j for j in jobs if j[0] in args.only]
    victim = None
    bs = cfg["victim"]["batch_size"]
    for s, c in jobs:
        key = f"{s}/{c}"
        done = caps["captions"].setdefault(key, {})
        todo = [n for n in names if n not in done and os.path.exists(os.path.join(dirs[s], n))]
        if not todo:
            continue
        if victim is None:
            victim = Victim(cfg)
            caps.update(model=victim.name, prompt=cfg["victim"]["prompt"], decoding="greedy",
                        max_new_tokens=cfg["victim"]["max_new_tokens"])
        for i in range(0, len(todo), bs):
            chunk = todo[i:i + bs]
            x = conds[c](load_images([os.path.join(dirs[s], n) for n in chunk]).cuda()).clamp(0, 1)
            done.update(zip(chunk, victim.caption([to_pil(xi) for xi in x])))
        with open(cap_path, "w") as f:
            json.dump(caps, f, indent=1)
        print(f"{key}: +{len(todo)} (total {len(done)})", flush=True)
    del victim
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
