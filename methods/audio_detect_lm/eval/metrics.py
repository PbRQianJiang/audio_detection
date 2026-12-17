"""Metric computation for speech deepfake detection."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def _tpr_at_fpr(scores: np.ndarray, labels: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    valid = fpr <= target_fpr
    return float(tpr[valid].max()) if valid.any() else 0.0


def _best_accuracy(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    _, _, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    candidates = np.concatenate(([-np.inf], thresholds, [np.inf]))
    accuracies = np.asarray([((scores >= t) == labels).mean() for t in candidates])
    i = int(np.argmax(accuracies))
    return float(accuracies[i]), float(candidates[i])


def compute_all_metrics(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    p_spoof: float = 0.05,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
) -> dict[str, float]:
    """Compute EER, AUROC, average precision, and threshold metrics.

    Labels use 0 for bona fide and 1 for spoofed. Higher scores indicate
    stronger spoof evidence.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if s.shape != y.shape:
        raise ValueError(f"scores/labels shape mismatch: {s.shape} vs {y.shape}")
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    out: dict[str, float] = {"n": float(len(y)), "n_pos": float(n_pos), "n_neg": float(n_neg)}
    if n_pos == 0 or n_neg == 0:
        for key in ("eer", "eer_threshold", "min_dcf", "act_dcf", "auroc", "pr_auc",
                    "tpr_at_1fpr", "tpr_at_5fpr", "best_acc", "best_acc_threshold", "best_f1", "cllr"):
            out[key] = float("nan")
        return out

    fpr, tpr, thresholds = roc_curve(y, s, drop_intermediate=False)
    fnr = 1.0 - tpr
    i_eer = int(np.argmin(np.abs(fpr - fnr)))
    out["eer"] = float((fpr[i_eer] + fnr[i_eer]) / 2.0)
    out["eer_threshold"] = float(thresholds[i_eer])
    costs = c_miss * p_spoof * fnr + c_fa * (1.0 - p_spoof) * fpr
    normalizer = min(c_miss * p_spoof, c_fa * (1.0 - p_spoof))
    out["min_dcf"] = float(costs.min() / normalizer) if normalizer > 0 else float("nan")
    out["act_dcf"] = float("nan")
    out["auroc"] = float(roc_auc_score(y, s))
    out["pr_auc"] = float(average_precision_score(y, s))
    out["tpr_at_1fpr"] = _tpr_at_fpr(s, y, 0.01)
    out["tpr_at_5fpr"] = _tpr_at_fpr(s, y, 0.05)
    out["best_acc"], out["best_acc_threshold"] = _best_accuracy(s, y)
    predictions = s >= out["best_acc_threshold"]
    tp = int(np.sum(predictions & (y == 1)))
    fp = int(np.sum(predictions & (y == 0)))
    fn = int(np.sum(~predictions & (y == 1)))
    denom = 2 * tp + fp + fn
    out["best_f1"] = float(2 * tp / denom) if denom else 0.0
    out["cllr"] = float("nan")
    return out

def boot_ci(scores, labels, B: int = 1000, seed: int = 0, q_lo: float = 2.5, q_hi: float = 97.5):
    """Stratified bootstrap 95% CI for AUROC.

    Resamples positives and negatives independently with replacement (B times),
    computes AUROC each time. Returns (mean, lo, hi, n_valid).
    """
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos_idx = np.where(y == 1)[0]; neg_idx = np.where(y == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        a = roc_auc_score(y, s) if len(set(y)) >= 2 else float("nan")
        return float(a), float("nan"), float("nan"), 0
    aucs = []
    for _ in range(B):
        ip = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        ineg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([ip, ineg])
        try:
            aucs.append(roc_auc_score(y[idx], s[idx]))
        except Exception:
            pass
    if not aucs:
        return float("nan"), float("nan"), float("nan"), 0
    a = np.array(aucs)
    return float(a.mean()), float(np.percentile(a, q_lo)), float(np.percentile(a, q_hi)), int(len(aucs))


def paired_bootstrap_delta(scores_a, scores_b, labels, B: int = 1000, seed: int = 0):
    """Paired bootstrap delta AUROC = AUROC(b) - AUROC(a) on the same resampled
    set of utterances. Returns dict {mean_a, mean_b, mean_delta, lo, hi, p_b_gt_a}.
    """
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos_idx = np.where(y == 1)[0]; neg_idx = np.where(y == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return {"mean_delta": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_b_gt_a": float("nan")}
    aas, bbs, deltas = [], [], []
    for _ in range(B):
        ip = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        ineg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([ip, ineg])
        try:
            aa = roc_auc_score(y[idx], sa[idx])
            bb = roc_auc_score(y[idx], sb[idx])
            aas.append(aa); bbs.append(bb); deltas.append(bb - aa)
        except Exception:
            pass
    aas = np.array(aas); bbs = np.array(bbs); deltas = np.array(deltas)
    return {
        "mean_a": float(aas.mean()) if len(aas) else float("nan"),
        "mean_b": float(bbs.mean()) if len(bbs) else float("nan"),
        "mean_delta": float(deltas.mean()) if len(deltas) else float("nan"),
        "lo": float(np.percentile(deltas, 2.5)) if len(deltas) else float("nan"),
        "hi": float(np.percentile(deltas, 97.5)) if len(deltas) else float("nan"),
        "p_b_gt_a": float((deltas > 0).mean()) if len(deltas) else float("nan"),
        "B": int(len(deltas)),
    }
