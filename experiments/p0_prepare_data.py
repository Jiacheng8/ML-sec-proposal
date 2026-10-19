"""Prepare 224x224 clean / calibration / target PNGs and the pairing manifest.

Pairing reproduces M-Attack's generate_adversarial_samples.py: it zips two torchvision
ImageFolders (clean, target), both of which list files in lexicographic order.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proxygate.data import load_config  # noqa: E402

IMG_EXT = (".png", ".jpg", ".jpeg")


def numeric_key(name):
    stem = os.path.splitext(name)[0]
    return (0, int(stem)) if stem.isdigit() else (1, stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    p, size = cfg["paths"], cfg["data"]["image_size"]
    # Same resize as M-Attack (Resize shorter side, bicubic, then CenterCrop)
    prep = T.Compose([T.Resize(size, interpolation=InterpolationMode.BICUBIC), T.CenterCrop(size)])

    def content_hash(img):
        return hashlib.md5(np.asarray(img).tobytes()).hexdigest()

    def export(src_dir, names, dst_dir):
        os.makedirs(dst_dir, exist_ok=True)
        hashes = {}
        for n in names:
            img = prep(Image.open(os.path.join(src_dir, n)).convert("RGB"))
            out = os.path.splitext(n)[0] + ".png"
            img.save(os.path.join(dst_dir, out))
            hashes[out] = content_hash(img)
        return hashes

    clean_names = sorted(f for f in os.listdir(p["clean_src"]) if f.lower().endswith(IMG_EXT))
    tgt_names = sorted(f for f in os.listdir(p["target_src"]) if f.lower().endswith(IMG_EXT))
    n_eval = cfg["data"]["n_eval"]
    clean_names, tgt_names = clean_names[:n_eval], tgt_names[:n_eval]
    clean_h = export(p["clean_src"], clean_names, p["clean_dir"])
    export(p["target_src"], tgt_names, p["target_dir"])

    # Calibration: first n_calib images (numeric order) from the 1000-image NIPS17 pool
    # whose content does not match any eval image.
    eval_hashes = set(clean_h.values())
    pool = sorted((f for f in os.listdir(p["calib_src"]) if f.lower().endswith(IMG_EXT)), key=numeric_key)
    calib = []
    for n in pool:
        if len(calib) == cfg["data"]["n_calib"]:
            break
        img = prep(Image.open(os.path.join(p["calib_src"], n)).convert("RGB"))
        if content_hash(img) in eval_hashes:
            continue
        calib.append(n)
    calib_h = export(p["calib_src"], calib, p["calib_dir"])
    assert not (set(calib_h.values()) & eval_hashes), "calibration overlaps eval set"

    kw_path = os.path.join(p["target_src"], "keywords.json")
    keywords = {r["image"]: r["keywords"] for r in json.load(open(kw_path))} if os.path.exists(kw_path) else {}
    cap_path = os.path.join(p["target_src"], "caption.json")
    captions = {r["image"]: r["caption"] for r in json.load(open(cap_path))} if os.path.exists(cap_path) else {}

    pairs = [dict(name=os.path.splitext(c)[0] + ".png", source_file=c, target=os.path.splitext(t)[0] + ".png",
                  target_file=t, keywords=keywords.get(t, []), target_coco_captions=captions.get(t, []))
             for c, t in zip(clean_names, tgt_names)]
    manifest = dict(pairs=pairs, calib=sorted(calib_h, key=numeric_key),
                    note="pairs follow M-Attack's lexicographic ImageFolder zip; calib disjoint from eval by content hash")
    with open(p["manifest"], "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"eval pairs: {len(pairs)}  calib: {len(calib_h)}  -> {p['manifest']}")


if __name__ == "__main__":
    main()
