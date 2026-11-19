"""Seeded transform family for ProxyGate.

Each t_k is a single op drawn from the family with its parameters (including any
noise pattern / crop box) frozen at construction time, so t_k is a deterministic
function given the secret seed. Op types are assigned in seeded blocks: every
block is a random permutation of the family, so K >= len(family) covers every
op type. The family defaults to BASE_FAMILY; a config can restrict it with
`family`. Transform k depends only on (seed, k), so the first K transforms of a
K=16 draw are exactly the K-transform set (used by the K ablation).
"""
import io
import math
from dataclasses import dataclass

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.transforms import InterpolationMode

BASE_FAMILY = ["blur", "resize", "noise", "jitter", "jpeg"]
_BLOCK_OFFSET = 1_000_000


def _blur(x, sigma):
    k = 2 * math.ceil(3 * sigma) + 1
    return TF.gaussian_blur(x, [k, k], [sigma, sigma])


def _resize(x, scale):
    H, W = x.shape[-2:]
    h, w = max(1, round(H * scale)), max(1, round(W * scale))
    down = TF.resize(x, [h, w], interpolation=InterpolationMode.BILINEAR, antialias=True)
    return TF.resize(down, [H, W], interpolation=InterpolationMode.BILINEAR, antialias=True)


def _noise(x, std, noise_seed):
    g = torch.Generator().manual_seed(noise_seed)
    n = torch.randn(x.shape[1:], generator=g) * std
    return x + n.to(device=x.device, dtype=x.dtype)


def _jitter(x, brightness, contrast, saturation):
    x = TF.adjust_brightness(x, brightness)
    x = TF.adjust_contrast(x, contrast)
    return TF.adjust_saturation(x, saturation)


def jpeg_roundtrip(x, quality):
    """x: [B,3,H,W] float in [0,1] on any device -> JPEG-compressed copy (same device/dtype)."""
    out = []
    for img in x:
        arr = (img.detach().float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)
        dec = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
        out.append(torch.from_numpy(dec).permute(2, 0, 1))
    return torch.stack(out).to(device=x.device, dtype=x.dtype)


def _crop(x, top, left, height, width):
    """Box given as fractions of the image size; output resized back to the input size."""
    H, W = x.shape[-2:]
    i, j = round(top * H), round(left * W)
    h, w = max(1, round(height * H)), max(1, round(width * W))
    return TF.resized_crop(x, i, j, h, w, [H, W], interpolation=InterpolationMode.BILINEAR, antialias=True)


_APPLY = {
    "blur": _blur,
    "resize": _resize,
    "noise": _noise,
    "jitter": _jitter,
    "jpeg": jpeg_roundtrip,
    "crop": _crop,
}


@dataclass
class Transform:
    kind: str
    params: dict

    def __call__(self, x):
        return _APPLY[self.kind](x, **self.params).clamp(0, 1)

    def __repr__(self):
        p = ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in self.params.items())
        return f"{self.kind}({p})"


def _sample_crop_box(rng, scale, ratio=(3 / 4, 4 / 3)):
    # Same rejection procedure as torchvision RandomResizedCrop, in fractional coordinates.
    for _ in range(10):
        area = rng.uniform(*scale)
        r = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
        w, h = math.sqrt(area * r), math.sqrt(area / r)
        if w <= 1 and h <= 1:
            return dict(top=float(rng.uniform(0, 1 - h)), left=float(rng.uniform(0, 1 - w)), height=h, width=w)
    return dict(top=0.0, left=0.0, height=1.0, width=1.0)


def _sample_params(kind, rng, cfg):
    if kind == "blur":
        return dict(sigma=float(rng.uniform(*cfg["blur_sigma"])))
    if kind == "resize":
        return dict(scale=float(rng.uniform(*cfg["resize_scale"])))
    if kind == "noise":
        return dict(std=float(rng.uniform(*cfg["noise_std"])), noise_seed=int(rng.integers(0, 2**31 - 1)))
    if kind == "jitter":
        j = cfg["jitter"]
        return dict(brightness=float(rng.uniform(1 - j, 1 + j)), contrast=float(rng.uniform(1 - j, 1 + j)),
                    saturation=float(rng.uniform(1 - j, 1 + j)))
    if kind == "jpeg":
        lo, hi = cfg["jpeg_quality"]
        return dict(quality=int(rng.integers(lo, hi + 1)))
    if kind == "crop":
        return _sample_crop_box(rng, cfg["crop_scale"])
    raise ValueError(kind)


def sample_transforms(K, seed, cfg):
    """Draw K frozen transforms from the family described by cfg (the proxygate.transforms block)."""
    family = list(cfg.get("family") or BASE_FAMILY) + (["crop"] if cfg.get("use_crop", False) else [])
    n = len(family)
    transforms = []
    for k in range(K):
        block, pos = divmod(k, n)
        order = np.random.default_rng([seed, _BLOCK_OFFSET + block]).permutation(n)
        kind = family[order[pos]]
        rng = np.random.default_rng([seed, k])
        transforms.append(Transform(kind, _sample_params(kind, rng, cfg)))
    return transforms
