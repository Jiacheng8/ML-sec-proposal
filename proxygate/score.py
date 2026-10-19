"""ProxyGate score: s_f(x) = 1 - mean_k cos(f(x), f(t_k(x)));  s(x) = max_f s_f(x)."""
import warnings

import numpy as np
import torch

from .encoders import load_encoders
from .transforms import sample_transforms


@torch.no_grad()
def cosine_matrix(encoder, images, transforms, batch_size=50):
    """images: [N,3,H,W] in [0,1]. Returns [N, K] array of cos(f(x), f(t_k(x)))."""
    device = encoder.mean.device
    rows = []
    for i in range(0, len(images), batch_size):
        x = images[i:i + batch_size].to(device)
        e = encoder(torch.cat([x] + [t(x) for t in transforms]))  # one fused forward over x and all t_k(x)
        e = e.view(len(transforms) + 1, len(x), -1)
        rows.append((e[:1] * e[1:]).sum(-1).T.cpu())
    return torch.cat(rows).numpy()


def scores_from_cos(cos_by_enc, K=None, combine=("dinov2", "siglip")):
    """cos_by_enc: {encoder: [N, K_max]}. Uses the first K columns. Returns per-encoder and combined scores."""
    out = {f: 1.0 - c[:, :K].mean(axis=1) for f, c in cos_by_enc.items()}
    out["combined"] = np.max(np.stack([out[f] for f in combine]), axis=0)
    return out


def threshold_at_fpr(calib_scores, fpr=0.05):
    return float(np.quantile(calib_scores, 1.0 - fpr))


class ProxyGate:
    """Deployable gate: reject if s(x) > threshold, else pass x through unmodified."""

    def __init__(self, cfg, device="cuda", K=None, use_crop=None):
        pg = cfg["proxygate"]
        tcfg = dict(pg["transforms"])
        if use_crop is not None:
            tcfg["use_crop"] = use_crop
        self.combine = tuple(pg["encoders"])
        if pg.get("seed_is_public"):
            warnings.warn(f"ProxyGate is using the public pilot seed; set ${pg['seed_env']} to a private seed "
                          "for any deployment or main evaluation.", stacklevel=2)
        self.transforms = sample_transforms(K or pg["K"], pg["secret_seed"], tcfg)
        self.encoders = load_encoders(self.combine, cfg, device=device)
        self.batch_size = pg.get("batch_size", 50)
        self.threshold = None

    def score_all(self, images):
        """Per-encoder scores and the combined score."""
        cos = {f: cosine_matrix(e, images, self.transforms, self.batch_size) for f, e in self.encoders.items()}
        return scores_from_cos(cos, combine=self.combine)

    def score(self, images):
        return self.score_all(images)["combined"]

    def calibrate(self, calib_images, fpr=0.05):
        self.threshold = threshold_at_fpr(self.score(calib_images), fpr)
        return self.threshold

    def __call__(self, images):
        """Returns (reject_mask, scores)."""
        s = self.score(images)
        return s > self.threshold, s
