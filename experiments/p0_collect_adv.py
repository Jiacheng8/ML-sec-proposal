"""Collect M-Attack outputs (<mattack_out>/shard*/img/<hash>/nips17/*.png) into adv_dir and verify the L_inf budget."""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proxygate.data import load_config, load_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None, help="M-Attack output dir (default: paths.mattack_out)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    p = cfg["paths"]
    args.src = args.src or p["mattack_out"]
    os.makedirs(p["adv_dir"], exist_ok=True)
    found = {os.path.basename(f): f for f in glob.glob(os.path.join(args.src, "shard*", "img", "*", "*", "*.png"))}
    stats, missing = {}, []
    for r in load_manifest(cfg)["pairs"]:
        n = r["name"]
        if n not in found:
            missing.append(n)
            continue
        shutil.copy(found[n], os.path.join(p["adv_dir"], n))
        a = np.asarray(Image.open(found[n]).convert("RGB"), dtype=np.int16)
        c = np.asarray(Image.open(os.path.join(p["clean_dir"], n)).convert("RGB"), dtype=np.int16)
        d = np.abs(a - c)
        stats[n] = dict(linf=int(d.max()), mean_abs=float(d.mean()))
    linf = [s["linf"] for s in stats.values()]
    summary = dict(n_collected=len(stats), missing=missing,
                   linf_max=max(linf) if linf else None, linf_min=min(linf) if linf else None,
                   mean_abs_mean=float(np.mean([s["mean_abs"] for s in stats.values()])) if stats else None,
                   per_image=stats)
    with open(os.path.join(p["adv_dir"], "collect_stats.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print({k: v for k, v in summary.items() if k != "per_image"})


if __name__ == "__main__":
    main()
