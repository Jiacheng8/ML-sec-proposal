"""Collect attack outputs (<attack_out>/<name>/shard*/img/<hash>/nips17/*.png) into data/main/adv_<name>
and verify the L_inf budget against the prepared clean images."""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from proxygate.data import load_config, load_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", required=True, help="attack run name, e.g. mattack, foa, mattack_sanity2")
    ap.add_argument("--src", default=None, help="folder holding shard*/img/... (default: <attack_out>/<attack>)")
    ap.add_argument("--dst", default=None, help="default: data/main/adv_<attack>")
    ap.add_argument("--pairs-file", default=None,
                    help="lines '<clean path> <target path> <name>' (gen_attack.sh PAIRS_FILE) instead of the manifest")
    ap.add_argument("--config", default=os.path.join("configs", "main.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    p = cfg["paths"]
    src = args.src or os.path.join(p["attack_out"], args.attack)
    dst = args.dst or os.path.join(p["work_dir"], "data", "main", f"adv_{args.attack}")
    os.makedirs(dst, exist_ok=True)
    found = {}
    for f in glob.glob(os.path.join(src, "shard*", "img", "*", "*", "*.png")):
        n = os.path.basename(f)
        assert n not in found, f"{n} produced twice ({found[n]}, {f})"
        found[n] = f
    stats, missing = {}, []
    if args.pairs_file:
        items = [(ln.split()[2], ln.split()[0]) for ln in open(args.pairs_file) if ln.strip()]
    else:
        items = [(r["name"], os.path.join(p["clean_dir"], r["name"])) for r in load_manifest(cfg)["pairs"]]
    for n, clean_path in items:
        if n not in found:
            missing.append(n)
            continue
        shutil.copy(found[n], os.path.join(dst, n))
        a = np.asarray(Image.open(found[n]).convert("RGB"), dtype=np.int16)
        c = np.asarray(Image.open(clean_path).convert("RGB"), dtype=np.int16)
        assert a.shape == c.shape, (n, a.shape, c.shape)
        d = np.abs(a - c)
        stats[n] = dict(linf=int(d.max()), mean_abs=float(d.mean()))
    linf = [s["linf"] for s in stats.values()]
    summary = dict(attack=args.attack, n_collected=len(stats), n_missing=len(missing), missing=missing[:20],
                   linf_max=max(linf) if linf else None, linf_min=min(linf) if linf else None,
                   mean_abs_mean=float(np.mean([s["mean_abs"] for s in stats.values()])) if stats else None,
                   per_image=stats)
    with open(os.path.join(dst, "collect_stats.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print({k: v for k, v in summary.items() if k not in ("per_image", "missing")})
    if linf and max(linf) > 16:
        sys.exit(f"L_inf budget exceeded: {max(linf)}/255")


if __name__ == "__main__":
    main()
