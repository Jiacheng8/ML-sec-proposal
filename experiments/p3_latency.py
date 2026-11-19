"""P3: latency / memory overhead of ProxyGate vs. the zero-cost baselines and the victim LVLM call.

Measures wall-clock (CUDA-synchronized) per-image latency at batch 1 and throughput at batch 32 for
ProxyGate (K transforms x {DINOv2, SigLIP}, fp16, fused forward per encoder), the blur/JPEG baselines,
and one greedy one-sentence caption from the victim. NOTE: the GPUs on this machine are shared with
other users' jobs, so absolute numbers are inflated and noisy; the GPU state is recorded with the results.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torchvision.transforms.functional as TF

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proxygate.data import eval_paths, load_config, load_images, results_dir  # noqa: E402
from proxygate.score import ProxyGate  # noqa: E402
from proxygate.transforms import jpeg_roundtrip  # noqa: E402
from proxygate.victim import Victim, to_pil  # noqa: E402


def timed(fn, n_warmup=3):
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1000.0


def per_image_ms(fn, images, n_warmup=5):
    for i in range(n_warmup):
        fn(images[i:i + 1])
    out = []
    for i in range(len(images)):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn(images[i:i + 1])
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t) * 1000.0)
    return dict(median_ms=float(np.median(out)), p90_ms=float(np.percentile(out, 90)), n=len(out))


def gpu_state():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip().splitlines()
    except OSError:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-victim", type=int, default=20)
    ap.add_argument("--skip-victim", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    torch.backends.cudnn.benchmark = True
    paths = eval_paths(cfg, args.limit)
    x = load_images(paths["clean"]).cuda()
    res = dict(gpu_state_before=gpu_state(), visible_device=torch.cuda.get_device_name(0), n_images=len(x))

    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    gate = ProxyGate(cfg)
    res["proxygate_weights_MiB"] = (torch.cuda.memory_allocated() - base) / 2**20
    res["K"] = len(gate.transforms)
    if gate.mode != "max_raw":  # e.g. zmax (main evaluation) needs calibration statistics before scoring
        gate.calibrate(load_images(paths["calib"]), cfg["proxygate"]["fpr"])

    res["proxygate_bs1"] = per_image_ms(gate.score, x)
    # breakdown at batch 1: transforms only (incl. CPU JPEG round-trips) vs. encoder forwards only
    res["transforms_only_bs1"] = per_image_ms(lambda b: [t(b) for t in gate.transforms], x)
    xs9 = lambda b: torch.cat([b] + [t(b) for t in gate.transforms])  # noqa: E731
    pre = [xs9(x[i:i + 1]) for i in range(len(x))]
    def enc_only(b, it=iter(range(10**9))):  # noqa: E306
        i = next(it) % len(pre)
        for e in gate.encoders.values():
            e(pre[i])
    res["encoders_only_bs1"] = per_image_ms(enc_only, x)
    bs = min(32, len(x))
    ms = timed(lambda: gate.score(x[:bs]))
    res["proxygate_bs32"] = dict(batch=bs, ms_per_batch=ms, ms_per_image=ms / bs, images_per_s=1000.0 * bs / ms)
    res["proxygate_peak_MiB_bs32"] = (torch.cuda.max_memory_allocated() - base) / 2**20

    k = 7
    res["blur_sigma1_bs1"] = per_image_ms(lambda b: TF.gaussian_blur(b, [k, k], [1.0, 1.0]), x)
    res["jpeg_q75_bs1"] = per_image_ms(lambda b: jpeg_roundtrip(b, 75), x)
    del gate
    torch.cuda.empty_cache()

    if not args.skip_victim:
        victim = Victim(cfg)
        pil = [to_pil(xi) for xi in x[: args.n_victim]]
        for p in pil[:3]:
            victim.caption([p])
        lat = []
        for p in pil:
            torch.cuda.synchronize()
            t = time.perf_counter()
            victim.caption([p])
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t) * 1000.0)
        res["victim"] = dict(model=victim.name, median_ms=float(np.median(lat)), p90_ms=float(np.percentile(lat, 90)), n=len(lat))
        res["overhead_vs_victim_pct"] = 100.0 * res["proxygate_bs1"]["median_ms"] / res["victim"]["median_ms"]
    res["gpu_state_after"] = gpu_state()

    out_dir = results_dir(cfg)
    tag = f"_sanity{args.limit}" if args.limit else ""
    rows = [("ProxyGate (K=%d, DINOv2+SigLIP, fp16), batch 1" % res["K"], res["proxygate_bs1"]),
            ("  of which: K transforms only", res["transforms_only_bs1"]),
            ("  of which: encoder forwards only (2 x fused batch of K+1)", res["encoders_only_bs1"]),
            ("Blur sigma=1 baseline, batch 1", res["blur_sigma1_bs1"]),
            ("JPEG q=75 baseline, batch 1", res["jpeg_q75_bs1"])]
    if "victim" in res:
        rows.append((f"Victim {res['victim']['model']} one-sentence caption, batch 1", res["victim"]))
    md = [f"## P3 results — {res['visible_device']} (shared GPU; see note), n = {len(x)} images", "",
          "| Component | median ms/image | p90 ms/image |", "|---|---|---|"]
    md += [f"| {name} | {m['median_ms']:.1f} | {m['p90_ms']:.1f} |" for name, m in rows]
    md += ["", f"- ProxyGate batch {bs}: {res['proxygate_bs32']['ms_per_image']:.1f} ms/image "
           f"({res['proxygate_bs32']['images_per_s']:.0f} images/s)",
           f"- ProxyGate weights on GPU: {res['proxygate_weights_MiB']:.0f} MiB; peak extra memory at batch {bs}: "
           f"{res['proxygate_peak_MiB_bs32']:.0f} MiB"]
    if "victim" in res:
        md.append(f"- ProxyGate batch-1 latency = {res['overhead_vs_victim_pct']:.1f}% of one victim caption call")
    md.append(f"- GPU state before run (other users' jobs present): {res['gpu_state_before']}")
    with open(os.path.join(out_dir, f"p3_results{tag}.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out_dir, f"p3_results{tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
