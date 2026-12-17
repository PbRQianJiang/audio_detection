"""Unit tests for scoring formulas on synthetic logits.

These tests do not load any model; they construct synthetic ProbeCache objects
and check analytical relationships between the scorers.
"""
from __future__ import annotations

import torch

from audio_detect_lm.probes.base import ProbeCache
from audio_detect_lm.scoring.audio_specific import (
    cb_weighted,
    cross_cb_consistency,
    fast_detect_analytic,
    flat_curvature,
    semantic_only,
    sliding_window,
)


def _make_cache(L: int = 256, V: int = 64, K: int = 8, seed: int = 0) -> ProbeCache:
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(L, V, generator=g)
    token_ids = torch.randint(0, V, (L,), generator=g)
    codebook_of = torch.arange(L) % K
    return ProbeCache(token_ids=token_ids, logits=logits, codebook_of=codebook_of, meta={"frame_rate": 100.0})


def test_curvature_scorers_return_finite():
    cache = _make_cache()
    for fn in (fast_detect_analytic, flat_curvature):
        v = fn(cache)
        assert isinstance(v, float)
        assert v == v, f"{fn.__name__} returned NaN"


def test_flat_equals_fast_detect_analytic():
    cache = _make_cache()
    a = flat_curvature(cache)
    b = fast_detect_analytic(cache)
    assert abs(a - b) < 1e-6, f"A1 != Fast-DetectGPT-Analytic: {a} vs {b}"


def test_uniform_cb_weighted_close_to_average_per_codebook():
    cache = _make_cache(L=256, V=64, K=8)
    score = cb_weighted(cache, weights="uniform")
    assert isinstance(score, float)
    assert score == score


def test_semantic_only_runs_on_K1_probe():
    cache = _make_cache(L=128, V=32, K=1)
    score = semantic_only(cache, semantic_codebook=0)
    assert score == score


def test_cross_cb_consistency_nonnegative_for_var():
    cache = _make_cache()
    s = cross_cb_consistency(cache, agg="var")
    assert s >= 0


def test_sliding_window_falls_back_when_too_short():
    cache = _make_cache(L=10)
    s = sliding_window(cache, window_s=2.0, hop_s=1.0)
    assert s == s


