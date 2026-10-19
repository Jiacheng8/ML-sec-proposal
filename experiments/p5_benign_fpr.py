"""P5: false-positive rate of the NIPS17-calibrated ProxyGate threshold on benign, distribution-shifted images.

Benign sets:
  * screenshots : --screens-dir if given; otherwise 100 unique GUI screenshots from the public ScreenSpot benchmark
                  (bevaya/ScreenSpot, parquet shard 0: iOS / macOS / Windows), resized like the NIPS17 images.
  * coco_photos : the 100 M-Attack target photos (benign natural images from another source; the key name is
                  historical, as M-Attack does not state where its main target images come from).
  * nips17_jpeg75 : the 100 clean NIPS17 eval images after a benign JPEG q=75 re-encode.
"""
import argparse
import io
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proxygate.data import eval_paths, load_config, load_images, results_dir  # noqa: E402
from proxygate.score import ProxyGate, threshold_at_fpr  # noqa: E402
from proxygate.transforms import jpeg_roundtrip  # noqa: E402

SCREENSPOT_REPO, SCREENSPOT_FILE = "bevaya/ScreenSpot", "data/test-00000-of-00003.parquet"
QUOTA = {"ios": 26, "macos": 37, "windows": 37}


def prepare_screenspot(cfg):
    import pyarrow.parquet as pq
    parquet, out_dir = cfg["paths"]["screenspot_parquet"], cfg["paths"]["screenspot_dir"]
    if not os.path.exists(parquet):
        from huggingface_hub import hf_hub_download
        hf_hub_download(SCREENSPOT_REPO, SCREENSPOT_FILE, repo_type="dataset",
                        local_dir=os.path.dirname(os.path.dirname(parquet)))
    size = cfg["data"]["image_size"]
    prep = T.Compose([T.Resize(size, interpolation=InterpolationMode.BICUBIC), T.CenterCrop(size)])
    df = pq.read_table(parquet, columns=["file_name", "data_source", "image"]).to_pandas()
    df = df.drop_duplicates("file_name").sort_values("file_name")
    os.makedirs(out_dir, exist_ok=True)
    meta = {}
    for src, n in QUOTA.items():
        for _, r in df[df.data_source == src].head(n).iterrows():
            img = prep(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"))
            name = os.path.splitext(os.path.basename(r["file_name"]))[0] + ".png"
            img.save(os.path.join(out_dir, name))
            meta[name] = src
    json.dump(meta, open(os.path.join(out_dir, "platform.json"), "w"), indent=1)
    return meta


def boot_rate(v, n, seed, ci):
    rng = np.random.default_rng(seed)
    d = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return float(v.mean()), [float(np.quantile(d, (1 - ci) / 2)), float(np.quantile(d, 1 - (1 - ci) / 2))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--screens-dir", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    pg, ev = cfg["proxygate"], cfg["eval"]
    paths = eval_paths(cfg, args.limit)

    if args.screens_dir:
        sdir, platform = args.screens_dir, {}
    else:
        sdir = cfg["paths"]["screenspot_dir"]
        platform = (json.load(open(os.path.join(sdir, "platform.json"))) if os.path.exists(os.path.join(sdir, "platform.json"))
                    else prepare_screenspot(cfg))
    snames = sorted(f for f in os.listdir(sdir) if f.lower().endswith((".png", ".jpg", ".jpeg")))[: args.limit]
    prep = T.Compose([T.Resize(cfg["data"]["image_size"], interpolation=InterpolationMode.BICUBIC),
                      T.CenterCrop(cfg["data"]["image_size"]), T.ToTensor()])
    screens = torch.stack([prep(Image.open(os.path.join(sdir, n)).convert("RGB")) for n in snames])

    gate = ProxyGate(cfg)
    s_cal_all = gate.score_all(load_images(paths["calib"]))
    thr_all = {f: threshold_at_fpr(v, pg["fpr"]) for f, v in s_cal_all.items()}
    thr = thr_all["combined"]
    clean = load_images(paths["clean"])
    sets = {"nips17_clean (reference)": clean, "screenshots": screens,
            "coco_photos": load_images(paths["target"]), "nips17_jpeg75": jpeg_roundtrip(clean, 75)}
    res = dict(threshold=thr, sets={})
    for name, x in sets.items():
        s_all = gate.score_all(x)
        s = s_all["combined"]
        fpr, ci = boot_rate(s > thr, ev["n_bootstrap"], ev["bootstrap_seed"], ev["ci"])
        res["sets"][name] = dict(n=len(s), fpr=fpr, fpr_ci=ci, mean_score=float(s.mean()), median_score=float(np.median(s)),
                                 per_encoder_fpr={f: float((s_all[f] > thr_all[f]).mean()) for f in gate.combine})
        if name == "screenshots" and platform:
            res["sets"][name]["by_platform"] = {
                p: dict(n=int(m.sum()), fpr=float((s[m] > thr).mean()))
                for p in sorted(set(platform.values()))
                for m in [np.array([platform.get(n) == p for n in snames])] if m.any()}

    out_dir = results_dir(cfg)
    tag = f"_sanity{args.limit}" if args.limit else ""
    md = [f"## P5 results — benign FPR at the NIPS17-calibrated 5%-FPR threshold ({thr:.4f}), K={pg['K']}", "",
          "| Benign set | n | ProxyGate FPR [95% CI] | DINOv2-only FPR | SigLIP-only FPR | mean score | median score |",
          "|---|---|---|---|---|---|---|"]
    for name, r in res["sets"].items():
        pe = r["per_encoder_fpr"]
        md.append(f"| {name} | {r['n']} | {100 * r['fpr']:.0f}% [{100 * r['fpr_ci'][0]:.0f}, {100 * r['fpr_ci'][1]:.0f}] | "
                  f"{100 * pe['dinov2']:.0f}% | {100 * pe['siglip']:.0f}% | {r['mean_score']:.4f} | {r['median_score']:.4f} |")
    bp = res["sets"]["screenshots"].get("by_platform")
    if bp:
        md += ["", "Screenshots by platform: " + ", ".join(f"{p} {100 * v['fpr']:.0f}% (n={v['n']})" for p, v in bp.items())]
    md.append("")
    md.append(f"Screenshots source: {'user folder ' + sdir if args.screens_dir else 'ScreenSpot (bevaya/ScreenSpot) test shard 0, first unique files per platform, resize-224 + center-crop'}")
    with open(os.path.join(out_dir, f"p5_results{tag}.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out_dir, f"p5_results{tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
