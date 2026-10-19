"""Extract the measured M-Attack generation cost from the pilot's shard logs (no new runs).

Per image: the elapsed time of the 300-step optimisation as printed by tqdm ("300/300 [MM:SS<...").
Per shard: wall-clock from launch (mattack_out/launch_time.txt if present, else the mtime of
mattack_out/commands.txt, which gen_mattack.sh writes at launch) to the last saved PNG; this also
includes loading the three surrogate models.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proxygate.data import load_config, results_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    out_dir, logs_dir = cfg["paths"]["mattack_out"], cfg["paths"]["logs_dir"]
    per_image, shards = [], {}
    stamp = os.path.join(out_dir, "launch_time.txt")
    launch = float(open(stamp).read()) if os.path.exists(stamp) else os.path.getmtime(os.path.join(out_dir, "commands.txt"))
    for log in sorted(glob.glob(os.path.join(logs_dir, "mattack_shard*.log"))):
        s = re.search(r"shard(\d+)", log).group(1)
        text = open(log, errors="ignore").read()
        times = []
        for chunk in text.split("Processing image")[1:]:
            done = [int(m) * 60 + int(sec) for m, sec in re.findall(r"300/300 \[(\d+):(\d+)<", chunk)]
            if done:
                times.append(max(done))
        pngs = glob.glob(os.path.join(out_dir, f"shard{s}", "img", "*", "*", "*.png"))
        end = max(os.path.getmtime(p) for p in pngs)
        shards[s] = dict(n_images=len(times), n_pngs=len(pngs), wall_clock_min=(end - launch) / 60,
                         attack_s_median=float(np.median(times)))
        per_image += times
    t = np.array(per_image, dtype=float)
    res = dict(n_images=len(t), attack_s_per_image_median=float(np.median(t)), attack_s_per_image_mean=float(t.mean()),
               attack_s_per_image_min=float(t.min()), attack_s_per_image_max=float(t.max()),
               attack_gpu_hours_total=float(t.sum() / 3600), shards=shards,
               wall_clock_min_max_over_shards=float(max(v["wall_clock_min"] for v in shards.values())))
    md = ["## P0 — measured M-Attack generation cost (from the pilot's shard logs; no new runs)", "",
          "Official M-Attack defaults (300 steps, 3-model CLIP ensemble incl. LAION ViT-g/14, batch size 1), "
          "4 shards on 4 *shared* RTX 4090s (other users' jobs at ~80-100% utilisation).", "",
          f"- Optimisation time per image: median {res['attack_s_per_image_median']:.0f} s, mean "
          f"{res['attack_s_per_image_mean']:.0f} s (min {res['attack_s_per_image_min']:.0f}, max {res['attack_s_per_image_max']:.0f}), "
          f"n = {res['n_images']}",
          f"- Total optimisation time for the 100 images: {res['attack_gpu_hours_total']:.2f} GPU-hours",
          f"- Wall-clock for the 4 parallel shards, launch to last image (incl. model loading): "
          f"{res['wall_clock_min_max_over_shards']:.0f} min"]
    md += [f"  - shard {s}: {v['n_images']} images, median {v['attack_s_median']:.0f} s/image, wall-clock {v['wall_clock_min']:.0f} min"
           for s, v in sorted(shards.items())]
    out = results_dir(cfg)
    with open(os.path.join(out, "p0_attack_timing.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, "p0_attack_timing.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
