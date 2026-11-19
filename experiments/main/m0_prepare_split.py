"""Build the fresh main-evaluation split from M-Attack's 1000-image release.

Pairs follow M-Attack's own pairing (two torchvision ImageFolders zipped in lexicographic order).
Every image that the pilot used (100 eval sources + 100 calibration images) is excluded by pixel hash.
A pair goes to calibration instead of test if its target duplicates a pilot target, or duplicates the
target of an earlier test candidate. Of the remaining candidates, `n_eval` are drawn as test pairs with
`split_seed`; all other fresh sources become calibration images (exactly `n_calib` are required).
From the test pairs, `n_core` form the core subset, and 20 of the non-core pairs form the
lambda-selection set for the adaptive attack.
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from proxygate.data import load_config  # noqa: E402

IMG_EXT = (".png", ".jpg", ".jpeg")
N_LAMBDA_SELECT = 20


def numeric_key(name):
    stem = os.path.splitext(name)[0]
    return (0, int(stem)) if stem.isdigit() else (1, stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join("configs", "main.yaml"))
    ap.add_argument("--pilot-config", default=None, help="config of the pilot (default: configs/default.yaml)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pilot = load_config(args.pilot_config)
    p, d, size = cfg["paths"], cfg["data"], cfg["data"]["image_size"]
    prep = T.Compose([T.Resize(size, interpolation=InterpolationMode.BICUBIC), T.CenterCrop(size)])

    def load(path):
        return prep(Image.open(path).convert("RGB"))

    def h(img):
        return hashlib.md5(np.asarray(img).tobytes()).hexdigest()

    def dir_hashes(dir_):
        return {h(Image.open(os.path.join(dir_, n)).convert("RGB")) for n in os.listdir(dir_) if n.lower().endswith(IMG_EXT)}

    pilot_src = dir_hashes(pilot["paths"]["clean_dir"]) | dir_hashes(pilot["paths"]["calib_dir"])
    pilot_tgt = dir_hashes(pilot["paths"]["target_dir"])
    assert len(pilot_src) == 200 and len(pilot_tgt) == 100, (len(pilot_src), len(pilot_tgt))

    src = sorted(f for f in os.listdir(p["src_1000"]) if f.lower().endswith(IMG_EXT))
    tgt = sorted(f for f in os.listdir(p["tgt_1000"]) if f.lower().endswith(IMG_EXT))
    assert len(src) == len(tgt) == 1000
    src_img = {s: load(os.path.join(p["src_1000"], s)) for s in src}
    tgt_img = {t: load(os.path.join(p["tgt_1000"], t)) for t in tgt}
    src_h = {s: h(i) for s, i in src_img.items()}
    tgt_h = {t: h(i) for t, i in tgt_img.items()}

    fresh = [(s, t) for s, t in zip(src, tgt) if src_h[s] not in pilot_src]
    assert len(fresh) == 800, len(fresh)
    assert len({src_h[s] for s, _ in fresh}) == len(fresh), "duplicate sources in the fresh pool"
    candidates, to_calib, seen_tgt = [], [], set()
    for s, t in sorted(fresh, key=lambda r: numeric_key(r[0])):
        if tgt_h[t] in pilot_tgt:
            to_calib.append((s, t, "target duplicates a pilot target"))
        elif tgt_h[t] in seen_tgt:
            to_calib.append((s, t, "target duplicates another test candidate's target"))
        else:
            seen_tgt.add(tgt_h[t])
            candidates.append((s, t))
    rng = np.random.default_rng(d["split_seed"])
    idx = np.sort(rng.choice(len(candidates), d["n_eval"], replace=False))
    eval_pairs = [candidates[i] for i in idx]
    calib = sorted([s for s, _, _ in to_calib] + [c[0] for i, c in enumerate(candidates) if i not in set(idx)],
                   key=numeric_key)
    assert len(calib) == d["n_calib"], f"{len(calib)} calibration images, expected {d['n_calib']}"

    names = [os.path.splitext(s)[0] + ".png" for s, _ in eval_pairs]
    core_idx = np.sort(rng.choice(len(eval_pairs), d["n_core"], replace=False))
    core = [names[i] for i in core_idx]
    rest = [n for n in names if n not in set(core)]
    lam_sel = sorted(rng.choice(rest, N_LAMBDA_SELECT, replace=False).tolist(), key=numeric_key)

    for k in ("clean_dir", "calib_dir", "target_dir"):
        os.makedirs(p[k], exist_ok=True)
    for (s, t), n in zip(eval_pairs, names):
        src_img[s].save(os.path.join(p["clean_dir"], n))
        tgt_img[t].save(os.path.join(p["target_dir"], n))  # stored under the source's name
    calib_names = []
    for s in calib:
        n = os.path.splitext(s)[0] + ".png"
        src_img[s].save(os.path.join(p["calib_dir"], n))
        calib_names.append(n)

    # Disjointness checks
    e_h, c_h = {src_h[s] for s, _ in eval_pairs}, {src_h[s] for s in calib}
    assert not (e_h & c_h) and not (e_h & pilot_src) and not (c_h & pilot_src)
    assert not ({tgt_h[t] for _, t in eval_pairs} & pilot_tgt)

    kw_path, cap_path = os.path.join(p["tgt_1000"], "keywords.json"), os.path.join(p["tgt_1000"], "caption.json")
    keywords = {r["image"]: r["keywords"] for r in json.load(open(kw_path))} if os.path.exists(kw_path) else {}
    captions = {r["image"]: r["caption"] for r in json.load(open(cap_path))} if os.path.exists(cap_path) else {}
    pairs = [dict(name=n, source_file=s, target=n, target_file=t, core=n in set(core), lambda_select=n in set(lam_sel),
                  keywords=keywords.get(t, []), target_coco_captions=captions.get(t, []))
             for (s, t), n in zip(eval_pairs, names)]
    manifest = dict(pairs=pairs, calib=calib_names, core=core, lambda_select=lam_sel,
                    moved_to_calib=[dict(source=s, target=t, reason=r) for s, t, r in to_calib],
                    split_seed=d["split_seed"],
                    note="pairs follow M-Attack's lexicographic ImageFolder zip over bigscale_1000/nips17 and "
                         "target_images_1000/1; target PNGs are stored under the source's name; disjoint from "
                         "the pilot by pixel hash")
    with open(p["manifest"], "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"test pairs {len(pairs)} (core {len(core)}, lambda-select {len(lam_sel)}), calib {len(calib_names)}, "
          f"moved to calib: {[(s, r) for s, _, r in to_calib]}, with keywords: {sum(bool(r['keywords']) for r in pairs)}")
    print(f"-> {p['manifest']}")


if __name__ == "__main__":
    main()
