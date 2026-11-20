"""Thumbnails for the Figure 1 pipeline diagram (report/figures/ov_*.png).

Example: core pair 221, its M-Attack image. The transformed thumbnails use ILLUSTRATION transforms drawn
from a public seed with the v2 family (one blur, one resize, one JPEG); the evaluation's secret
transforms are never shown.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from proxygate.data import load_config, load_image  # noqa: E402
from proxygate.transforms import sample_transforms  # noqa: E402

NAME, ILLU_SEED, K_ILLU = "221.png", 7, 8


def main():
    from torchvision.utils import save_image
    cfg = load_config(os.path.join(REPO, "configs", "main.yaml"))
    p, pg = cfg["paths"], cfg["proxygate"]
    out = os.path.join(REPO, "report", "figures")
    os.makedirs(out, exist_ok=True)
    x = load_image(os.path.join(p["adv_dirs"]["mattack"], NAME))
    save_image(x, os.path.join(out, "ov_adv.png"))
    shown = {}
    for t in sample_transforms(K_ILLU, ILLU_SEED, dict(pg["transforms"])):
        if t.kind not in shown:
            shown[t.kind] = t
            save_image(t(x.unsqueeze(0))[0], os.path.join(out, f"ov_t_{t.kind}.png"))
    print({k: repr(t) for k, t in shown.items()})


if __name__ == "__main__":
    main()
