"""Additional experiment (not pre-registered): benign shift to GUI screenshots and per-domain calibration.

prepare : from all three ScreenSpot test shards, drop the 100 screenshots the pilot used (by file name), draw
          200 with a fixed seed (stratified by data_source), resize to 224 + center crop like the photos, and
          split them into 100 calibration and 100 test screenshots. Also writes a pairs file that pairs 50 of
          the test screenshots with core targets for M-Attack (run with gen_attack.sh, RUN_NAME=mattack_screens).
evaluate: v2 gate (private seed). FPR on test screenshots at the photo-calibrated threshold and at a threshold
          calibrated on the 100 calibration screenshots; TPR on the 50 attacked screenshots at both thresholds.
Writes results/main/extra/screens.{md,json}.
"""
import argparse
import glob
import io
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from proxygate.data import load_config, load_images, load_manifest, results_dir  # noqa: E402

N_CAL, N_TEST, N_ATTACK, SEED = 100, 100, 50, 20261120
GROUP = {"windows": "desktop", "macos": "desktop", "ios": "mobile", "android": "mobile",
         "gitlab": "web", "tool": "web", "shop": "web", "forum": "web"}


def prepare(cfg):
    import pyarrow.parquet as pq
    from PIL import Image
    from torchvision import transforms as T
    from torchvision.transforms import InterpolationMode
    W = cfg["paths"]["work_dir"]
    pilot = set(json.load(open(os.path.join(W, "data", "benign_screenspot", "platform.json"))))
    frames = [pq.read_table(f, columns=["file_name", "data_source", "image"]).to_pandas()
              for f in sorted(glob.glob(os.path.join(W, "downloads", "screenspot", "data", "*.parquet")))]
    import pandas as pd
    df = pd.concat(frames).drop_duplicates("file_name").sort_values("file_name").reset_index(drop=True)
    df["png"] = [os.path.splitext(os.path.basename(f))[0] + ".png" for f in df.file_name]
    df = df[~df.png.isin(pilot)].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    # stratified draw: each data_source contributes in proportion to its share of the pool
    take = df.groupby("data_source").size()
    quota = np.floor(take / take.sum() * (N_CAL + N_TEST)).astype(int)
    for s in (take / take.sum() * (N_CAL + N_TEST) - quota).sort_values(ascending=False).index:
        if quota.sum() >= N_CAL + N_TEST:
            break
        quota[s] += 1
    idx = np.concatenate([rng.choice(np.flatnonzero(df.data_source == s), quota[s], replace=False) for s in quota.index])
    rng.shuffle(idx)
    split = {"calib": idx[:N_CAL], "test": idx[N_CAL:]}
    size = cfg["data"]["image_size"]
    prep = T.Compose([T.Resize(size, interpolation=InterpolationMode.BICUBIC), T.CenterCrop(size)])
    meta = {}
    for k, ids in split.items():
        d = os.path.join(W, "data", "main", "screens", k)
        os.makedirs(d, exist_ok=True)
        for i in ids:
            r = df.iloc[i]
            prep(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")).save(os.path.join(d, r.png))
            meta[r.png] = dict(split=k, source=r.data_source, group=GROUP.get(r.data_source, r.data_source))
    test = sorted(n for n, v in meta.items() if v["split"] == "test")
    attacked = sorted(rng.choice(test, N_ATTACK, replace=False).tolist())
    core = [r for r in load_manifest(cfg)["pairs"] if r["core"]][:N_ATTACK]
    tgt = os.path.join(W, "M-Attack", "resources", "images", "target_images_1000", "1")
    with open(os.path.join(W, "data", "main", "screens", "attack_pairs.txt"), "w") as f:
        for n, r in zip(attacked, core):
            f.write(f"{os.path.join(W, 'data', 'main', 'screens', 'test', n)} {os.path.join(tgt, r['target_file'])} {n}\n")
    json.dump(dict(meta=meta, attacked=attacked, seed=SEED, pilot_excluded=len(pilot), pool=len(df)),
              open(os.path.join(W, "data", "main", "screens", "meta.json"), "w"), indent=1)
    print({k: len(v) for k, v in split.items()}, "attacked", len(attacked), "pool", len(df),
          "by group", {g: sum(v["group"] == g for v in meta.values()) for g in ("desktop", "mobile", "web")})


def evaluate(cfg):
    import torch
    from proxygate.metrics import bootstrap
    from proxygate.score import ProxyGate, threshold_at_fpr
    W, pg = cfg["paths"]["work_dir"], cfg["proxygate"]
    sd = os.path.join(W, "data", "main", "screens")
    meta = json.load(open(os.path.join(sd, "meta.json")))
    cal = sorted(n for n, v in meta["meta"].items() if v["split"] == "calib")
    test = sorted(n for n, v in meta["meta"].items() if v["split"] == "test")
    att = meta["attacked"]
    adv_dir = os.path.join(W, "data", "main", "adv_mattack_screens")
    linf = float(((load_images([os.path.join(adv_dir, n) for n in att]) -
                   load_images([os.path.join(sd, "test", n) for n in att])).abs().amax() * 255).round())
    gate = ProxyGate(cfg)
    m = load_manifest(cfg)
    thr_photo = gate.calibrate(load_images([os.path.join(cfg["paths"]["calib_dir"], n) for n in m["calib"]]), pg["fpr"])
    s = {"screen_cal": gate.score(load_images([os.path.join(sd, "calib", n) for n in cal])),
         "screen_test": gate.score(load_images([os.path.join(sd, "test", n) for n in test])),
         "screen_adv": gate.score(load_images([os.path.join(adv_dir, n) for n in att])),
         "photo_clean": gate.score(load_images([os.path.join(cfg["paths"]["clean_dir"], r["name"]) for r in m["pairs"]]))}
    thr_screen = threshold_at_fpr(s["screen_cal"], pg["fpr"])
    ti = {n: i for i, n in enumerate(test)}
    clean_att = s["screen_test"][[ti[n] for n in att]]

    def rate(v):
        v = np.asarray(v, float)
        rng = np.random.default_rng(0)
        d = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]
        return [float(v.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]

    res = dict(n_calib=len(cal), n_test=len(test), n_attacked=len(att), linf_255=linf,
               threshold_photo=thr_photo, threshold_screen=thr_screen, by_threshold={})
    for name, thr in (("photo-calibrated", thr_photo), ("screenshot-calibrated", thr_screen)):
        res["by_threshold"][name] = dict(
            fpr_screens=rate(s["screen_test"] > thr), tpr_attacked_screens=rate(s["screen_adv"] > thr),
            fpr_photos=rate(s["photo_clean"] > thr),
            fpr_by_group={g: float(np.mean([s["screen_test"][ti[n]] > thr for n in test if meta["meta"][n]["group"] == g]))
                          for g in ("desktop", "mobile", "web")},
            n_by_group={g: sum(meta["meta"][n]["group"] == g for n in test) for g in ("desktop", "mobile", "web")})
    det = bootstrap(clean_att, s["screen_adv"], s["screen_cal"], pg["fpr"], 1000, 0.95, 0)
    res["auroc_attacked_vs_clean_screens"] = [det["auroc"], *det["auroc_ci"]]
    xdir = os.path.join(results_dir(cfg), "extra")
    os.makedirs(xdir, exist_ok=True)
    json.dump(res, open(os.path.join(xdir, "screens.json"), "w"), indent=1)
    json.dump({k: [float(v) for v in vals] for k, vals in s.items()},  # per-image v2 scores, for the figure
              open(os.path.join(xdir, "screens_scores.json"), "w"))
    pct = lambda b: f"{100 * b[0]:.0f}% [{100 * b[1]:.0f}, {100 * b[2]:.0f}]"  # noqa: E731
    md = ["## Additional (not pre-registered): GUI screenshots and per-domain calibration (gate v2)", "",
          f"{len(cal)} calibration and {len(test)} test screenshots from ScreenSpot (not used in the pilot); "
          f"M-Attack (eps 16/255, L_inf {linf:.0f}/255) on {len(att)} of the test screenshots. "
          f"AUROC attacked vs. clean screenshots: {det['auroc']:.3f} [{det['auroc_ci'][0]:.3f}, {det['auroc_ci'][1]:.3f}].", "",
          "| Threshold | FPR, test screenshots | TPR, attacked screenshots | FPR, clean photos | FPR desktop / mobile / web |",
          "|---|---|---|---|---|"]
    for name, r in res["by_threshold"].items():
        g = r["fpr_by_group"]
        md.append(f"| {name} | {pct(r['fpr_screens'])} | {pct(r['tpr_attacked_screens'])} | {pct(r['fpr_photos'])} | "
                  f"{100 * g['desktop']:.0f}% / {100 * g['mobile']:.0f}% / {100 * g['web']:.0f}% "
                  f"(n = {r['n_by_group']['desktop']} / {r['n_by_group']['mobile']} / {r['n_by_group']['web']}) |")
    open(os.path.join(xdir, "screens.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    del gate
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "evaluate"])
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "main.yaml"))
    a = ap.parse_args()
    (prepare if a.step == "prepare" else evaluate)(load_config(a.config))
