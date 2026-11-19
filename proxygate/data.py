"""Image loading and the clean/adv/target manifest."""
import json
import os

import numpy as np
import torch
import yaml
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _deep_merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read_yaml(path):
    """Read a YAML config; a top-level `_base_: other.yaml` (relative to this file) is loaded first
    and overridden key by key."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("_base_", None)
    if base:
        cfg = _deep_merge(_read_yaml(os.path.join(os.path.dirname(os.path.abspath(path)), base)), cfg)
    return cfg


def load_config(path=None):
    """Load the YAML config, resolve paths against work_dir ($PROXYGATE_WORK overrides it) and pick
    the transform seed: $PROXYGATE_SECRET_SEED if set, else the file proxygate.seed_file (relative to
    work_dir) if the config names one and it exists, else the public pilot seed."""
    cfg = _read_yaml(path or os.path.join(REPO, "configs", "default.yaml"))
    p = cfg["paths"]
    work = os.environ.get("PROXYGATE_WORK", p["work_dir"])
    p["work_dir"] = work if os.path.isabs(work) else os.path.join(REPO, work)
    def resolve(v):
        if isinstance(v, dict):  # e.g. adv_dirs: {attack: path}
            return {k: resolve(x) for k, x in v.items()}
        return v if os.path.isabs(v) else os.path.join(p["work_dir"], v)

    for k, v in p.items():
        if k not in ("work_dir", "results_dir"):
            p[k] = resolve(v)
    pg = cfg["proxygate"]
    secret = os.environ.get(pg["seed_env"])
    seed_file = pg.get("seed_file")
    if secret is None and seed_file:
        seed_file = seed_file if os.path.isabs(seed_file) else os.path.join(p["work_dir"], seed_file)
        if os.path.exists(seed_file):
            with open(seed_file) as f:
                secret = f.read().strip()
    pg["seed_is_public"] = secret is None
    pg["secret_seed"] = pg["pilot_seed"] if secret is None else int(secret)
    return cfg


def results_dir(cfg):
    d = cfg["paths"]["results_dir"]
    d = d if os.path.isabs(d) else os.path.join(REPO, d)
    os.makedirs(d, exist_ok=True)
    return d


def load_image(path):
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def load_images(paths):
    return torch.stack([load_image(p) for p in paths])


def load_manifest(cfg):
    with open(cfg["paths"]["manifest"]) as f:
        return json.load(f)


def eval_paths(cfg, limit=None):
    """Paired lists (clean, adv, target) in manifest order, plus calibration paths."""
    m = load_manifest(cfg)
    p = cfg["paths"]
    pairs = m["pairs"]
    if limit:  # sanity mode: first N pairs whose adversarial image already exists
        pairs = [r for r in pairs if os.path.exists(os.path.join(p["adv_dir"], r["name"]))][:limit]
    clean = [os.path.join(p["clean_dir"], r["name"]) for r in pairs]
    adv = [os.path.join(p["adv_dir"], r["name"]) for r in pairs]
    tgt = [os.path.join(p["target_dir"], r["target"]) for r in pairs]
    calib = [os.path.join(p["calib_dir"], n) for n in (m["calib"][:limit] if limit else m["calib"])]
    return dict(names=[r["name"] for r in pairs], clean=clean, adv=adv, target=tgt, calib=calib,
                keywords=[r.get("keywords", []) for r in pairs])
