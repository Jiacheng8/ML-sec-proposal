"""A1: gate-aware adaptive attack (our implementation; see results/main/FROZEN.md).

M-Attack's FGSM loop (default config: eps 16/255, alpha 1/255, 300 steps, CLIP B/16 + B/32 + LAION
ViT-g/14 surrogates, source and target RandomResizedCrop(0.5-0.9)), with the gate penalty added:

    maximize   local_sim(x + delta)  -  lambda * s_hat(x + delta)
    s_hat(x) = sum_f ( 1 - mean_m cos(f(x), f(t_m(x))) - mu_f ) / sigma_f ,   f in {DINOv2-B, SigLIP-B}

The attacker knows the encoders, the transform family and its ranges, K, the threshold and the
calibration statistics (mu_f, sigma_f), but NOT the secret seed: each step draws M fresh transforms
from the family with the attacker's own RNG (EOT). JPEG gets a straight-through gradient (BPDA).
At lambda = 0 the gate term is skipped and the loop is M-Attack's (minus its unused global-similarity
forward, which only feeds logging).

Usage:
  python experiments/main/a1_adaptive.py --stats            # write gate calibration stats (no seed)
  python experiments/main/a1_adaptive.py --subset lambda_select --lam 0.1 --name a1sel_lam0.1 [--shard 0 --nshards 2]
  python experiments/main/a1_adaptive.py --grad-ratio --subset lambda_select --limit 2
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torchvision
from torchvision import transforms

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from proxygate.data import load_config, load_image, load_images, load_manifest, results_dir  # noqa: E402
from proxygate.encoders import load_encoders  # noqa: E402
from proxygate.transforms import sample_transforms  # noqa: E402

STATS_FILE = "gate_calibration.json"


def write_stats(cfg):
    """Calibrate the frozen gate on the calibration set; store only what the attacker may know."""
    from proxygate.score import ProxyGate
    gate = ProxyGate(cfg)
    thr = gate.calibrate(load_images([os.path.join(cfg["paths"]["calib_dir"], n) for n in load_manifest(cfg)["calib"]]),
                         cfg["proxygate"]["fpr"])
    out = dict(combine=gate.mode, threshold=thr, stats={f: dict(mean=m, std=s) for f, (m, s) in gate.stats.items()},
               n_calib=len(load_manifest(cfg)["calib"]), note="no seed or transform parameters stored")
    path = os.path.join(results_dir(cfg), STATS_FILE)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(out, "->", path)


class GateSurrogate:
    """Differentiable EOT estimate of the gate score, with transforms drawn from the public family."""

    def __init__(self, cfg, stats, M, attacker_seed, device):
        pg = cfg["proxygate"]
        self.tcfg = dict(pg["transforms"])
        self.encoders = load_encoders(pg["encoders"], cfg, device=device)
        self.stats = stats
        self.M = M
        self.rng = np.random.default_rng(attacker_seed)

    def __call__(self, x01):
        ts = sample_transforms(self.M, int(self.rng.integers(0, 2**31 - 1)), self.tcfg)
        views = [x01] + [x01 + (t(x01) - x01).detach() if t.kind == "jpeg" else t(x01) for t in ts]
        batch = torch.cat(views)
        z = 0.0
        for f, enc in self.encoders.items():
            e = enc.embed(batch)
            s_f = 1.0 - (e[:1] * e[1:]).sum(-1).mean()
            z = z + (s_f - self.stats[f]["mean"]) / self.stats[f]["std"]
        return z


def load_mattack(cfg, device):
    sys.path.insert(0, cfg["paths"]["mattack_dir"])
    from surrogates import (ClipB16FeatureExtractor, ClipB32FeatureExtractor, ClipLaionFeatureExtractor,
                            EnsembleFeatureExtractor, EnsembleFeatureLoss)
    models = [m().eval().to(device).requires_grad_(False)
              for m in (ClipB16FeatureExtractor, ClipB32FeatureExtractor, ClipLaionFeatureExtractor)]
    return EnsembleFeatureExtractor(models), EnsembleFeatureLoss(models)


def set_environment(seed=2023):  # as in M-Attack's generate_adversarial_samples.py
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "main.yaml"))
    ap.add_argument("--stats", action="store_true", help="only write the gate calibration stats")
    ap.add_argument("--subset", choices=["core", "lambda_select"], default="core")
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--name", default=None, help="output set name (default: a1_<subset>_lam<lam>)")
    ap.add_argument("--M", type=int, default=4, help="EOT transform draws per step")
    ap.add_argument("--attacker-seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--grad-ratio", action="store_true",
                    help="run lambda=0 and report |grad local_sim| / |grad s_hat| every 25 steps (for the lambda grid)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.stats:
        write_stats(cfg)
        return
    device = "cuda"
    p = cfg["paths"]
    cal = json.load(open(os.path.join(results_dir(cfg), STATS_FILE)))
    m = load_manifest(cfg)
    names = m[args.subset][:args.limit] if args.limit else m[args.subset]
    names = names[args.shard::args.nshards]
    name = args.name or f"a1_{args.subset}_lam{args.lam:g}"
    out_dir = os.path.join(p["work_dir"], "data", "main", f"adv_{name}")
    os.makedirs(out_dir, exist_ok=True)

    set_environment()
    ens_ext, ens_loss = load_mattack(cfg, device)
    crop = transforms.RandomResizedCrop(224, scale=(0.5, 0.9))  # M-Attack default model.crop_scale
    eps, alpha = 16.0, 1.0
    gate = GateSurrogate(cfg, cal["stats"], args.M, args.attacker_seed + 1000 * args.shard, device) \
        if (args.lam > 0 or args.grad_ratio) else None

    meta_path = os.path.join(out_dir, f"meta_shard{args.shard}.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    for n in names:
        if n in meta and os.path.exists(os.path.join(out_dir, n)):
            continue
        t0 = time.time()
        org = (load_image(os.path.join(p["clean_dir"], n)) * 255).round().unsqueeze(0).to(device)
        tgt = (load_image(os.path.join(p["target_dir"], n)) * 255).round().unsqueeze(0).to(device)
        delta = torch.zeros_like(org, requires_grad=True)
        ratios = []
        for step in range(args.steps):
            with torch.no_grad():
                ens_loss.set_ground_truth(crop(tgt))
            adv = org + delta
            local_sim = ens_loss(ens_ext(crop(adv)))
            loss = local_sim
            if args.grad_ratio and step % 25 == 0:
                g1 = torch.autograd.grad(local_sim, delta, retain_graph=True)[0]
                g2 = torch.autograd.grad(gate(torch.clamp(adv / 255, 0, 1)), delta)[0]
                ratios.append(float(g1.abs().sum() / (g2.abs().sum() + 1e-12)))
            elif args.lam > 0:
                loss = loss - args.lam * gate(torch.clamp(adv / 255, 0, 1))
            grad = torch.autograd.grad(loss, delta)[0]
            delta.data = torch.clamp(delta + alpha * torch.sign(grad), min=-eps, max=eps)
        adv = torch.clamp((org + delta) / 255.0, 0.0, 1.0)
        torchvision.utils.save_image(adv[0], os.path.join(out_dir, n))  # same rounding as M-Attack
        with torch.no_grad():
            rec = dict(local_sim_last=float(local_sim), seconds=time.time() - t0,
                       s_hat_final=float(gate(adv)) if gate is not None else None)
        if args.grad_ratio:
            rec["grad_ratio"] = ratios
        meta[n] = rec
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=1)
        print(f"[{name} shard {args.shard}] {n}: {rec}", flush=True)
    with open(os.path.join(out_dir, f"args_shard{args.shard}.json"), "w") as f:
        json.dump(vars(args), f, indent=1)


if __name__ == "__main__":
    main()
