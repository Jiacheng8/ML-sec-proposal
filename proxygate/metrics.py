"""Detection metrics with bootstrap CIs."""
import numpy as np
from sklearn.metrics import roc_auc_score

from .score import threshold_at_fpr


def detection_metrics(s_clean, s_adv, s_calib, fpr=0.05):
    thr = threshold_at_fpr(s_calib, fpr)
    y = np.r_[np.zeros(len(s_clean)), np.ones(len(s_adv))]
    return dict(
        auroc=float(roc_auc_score(y, np.r_[s_clean, s_adv])),
        tpr=float(np.mean(s_adv > thr)),            # TPR at the calibration-set 5%-FPR threshold
        fpr_eval=float(np.mean(s_clean > thr)),     # realized FPR on the held-out clean eval images
        threshold=thr,
    )


def bootstrap(s_clean, s_adv, s_calib, fpr=0.05, n=1000, ci=0.95, seed=0):
    """Paired bootstrap over (clean, adv) pairs; the calibration set is resampled too,
    so the TPR interval includes threshold uncertainty."""
    rng = np.random.default_rng(seed)
    point = detection_metrics(s_clean, s_adv, s_calib, fpr)
    draws = {k: [] for k in ("auroc", "tpr", "fpr_eval")}
    for _ in range(n):
        i = rng.integers(0, len(s_clean), len(s_clean))
        j = rng.integers(0, len(s_calib), len(s_calib))
        m = detection_metrics(s_clean[i], s_adv[i], s_calib[j], fpr)
        for k in draws:
            draws[k].append(m[k])
    a = (1 - ci) / 2
    for k, v in draws.items():
        point[f"{k}_ci"] = [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))]
    return point
