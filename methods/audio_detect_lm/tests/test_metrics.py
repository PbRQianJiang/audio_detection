"""Metric pipeline test: build synthetic (scores, labels) and check the panel."""
from __future__ import annotations

import numpy as np

from audio_detect_lm.eval.metrics import compute_all_metrics


def test_perfect_separation_gives_zero_eer_one_auroc():
    n = 200
    bona = np.random.default_rng(0).normal(loc=0.0, scale=0.2, size=n)
    spoof = np.random.default_rng(1).normal(loc=5.0, scale=0.2, size=n)
    scores = np.concatenate([bona, spoof])
    labels = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    m = compute_all_metrics(scores, labels)
    assert m["eer"] < 0.01, m["eer"]
    assert m["auroc"] > 0.99, m["auroc"]
    assert m["pr_auc"] > 0.99, m["pr_auc"]


def test_random_scores_give_chance():
    rng = np.random.default_rng(42)
    n = 500
    scores = rng.standard_normal(n * 2)
    labels = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    m = compute_all_metrics(scores, labels)
    assert 0.4 < m["eer"] < 0.6, m["eer"]
    assert 0.4 < m["auroc"] < 0.6, m["auroc"]


def test_metrics_robust_to_constant_scores():
    n = 100
    scores = np.zeros(n * 2)
    labels = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    m = compute_all_metrics(scores, labels)
    assert m["eer"] >= 0.0
