"""Scoring functions for codec-token and speech-encoder representations."""
from __future__ import annotations

from typing import Optional

import torch

from . import register_scorer
from ..probes.base import ProbeCache


def fast_detect_analytic(cache: ProbeCache) -> float:
    """Compute normalized conditional-probability curvature over all tokens."""
    logits = cache.logits
    labels = cache.token_ids
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    observed = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    mean = (probs * log_probs).sum(dim=-1)
    variance = (probs * log_probs.square()).sum(dim=-1) - mean.square()
    numerator = (observed - mean).sum()
    denominator = variance.sum().clamp(min=1e-12).sqrt()
    return float(numerator / denominator)


def _per_codebook_analytic(cache: ProbeCache) -> torch.Tensor:
    """Compute the analytic curvature per codebook, returning a [K] tensor.

    K = number of codebooks. Positions with no tokens in a codebook contribute 0.
    """
    logits = cache.logits  # [L, V]
    labels = cache.token_ids  # [L]
    cb = cache.codebook_of  # [L]
    K = int(cb.max().item()) + 1 if cb.numel() > 0 else 1

    lprobs = torch.log_softmax(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    log_lik = lprobs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)  # [L]
    mean_ref = (probs * lprobs).sum(dim=-1)  # [L]
    var_ref = (probs * torch.square(lprobs)).sum(dim=-1) - torch.square(mean_ref)  # [L]

    out = torch.zeros(K, dtype=log_lik.dtype)
    for k in range(K):
        mask = cb == k
        if not mask.any():
            continue
        num = (log_lik[mask] - mean_ref[mask]).sum()
        den = var_ref[mask].sum().clamp(min=1e-12).sqrt()
        out[k] = num / den
    return out


@register_scorer("fast_detect_analytic", sign=+1)
def fast_detect_score(cache: ProbeCache, **_) -> float:
    return fast_detect_analytic(cache)


@register_scorer("flat_curvature", sign=+1)
def flat_curvature(cache: ProbeCache, **_) -> float:
    return fast_detect_analytic(cache)


@register_scorer("cb_weighted", sign=+1)
def cb_weighted(
    cache: ProbeCache,
    *,
    weights: str | list[float] = "uniform",
    learned_weights: Optional[list[float]] = None,
    **_,
) -> float:
    """A2: per-codebook curvature, weighted aggregation.

    ``weights`` is either "uniform", "learned" (then ``learned_weights`` must
    be a length-K list), or a list of K floats.
    """
    sc = _per_codebook_analytic(cache)  # [K]
    K = sc.shape[0]
    if isinstance(weights, list):
        w = torch.tensor(weights, dtype=sc.dtype)
    elif weights == "learned":
        if learned_weights is None:
            raise ValueError("weights='learned' requires learned_weights=[...]")
        w = torch.tensor(learned_weights, dtype=sc.dtype)
    else:
        w = torch.full((K,), 1.0 / K, dtype=sc.dtype)
    if w.shape[0] != K:
        raise ValueError(f"weight length {w.shape[0]} != num_codebooks {K}")
    return float((sc * w).sum())


@register_scorer("semantic_only", sign=+1)
def semantic_only(cache: ProbeCache, *, semantic_codebook: int = 0, **_) -> float:
    """A3: Mimi codebook 0 (WavLM-distilled semantic) only.

    For non-RVQ probes (num_codebooks=1) this degenerates to flat_curvature.
    """
    sc = _per_codebook_analytic(cache)
    if semantic_codebook < 0 or semantic_codebook >= sc.shape[0]:
        return float(sc.mean())
    return float(sc[semantic_codebook])


@register_scorer("cross_cb_consistency", sign=+1)
def cross_cb_consistency(cache: ProbeCache, *, agg: str = "var", **_) -> float:
    """A4: variance of per-codebook curvature across codebooks.

    Sign convention (per §6 A4): AI audio has HIGHER cross-codebook variance,
    so we return the variance directly (sign=+1 in registry).
    """
    sc = _per_codebook_analytic(cache)
    if sc.shape[0] < 2:
        return 0.0
    if agg == "var":
        return float(sc.var(unbiased=False))
    if agg == "std":
        return float(sc.std(unbiased=False))
    if agg == "iqr":
        q75, q25 = sc.quantile(torch.tensor([0.75, 0.25]))
        return float(q75 - q25)
    raise ValueError(f"unknown agg {agg!r}")


@register_scorer("sliding_window", sign=+1)
def sliding_window(
    cache: ProbeCache,
    *,
    window_s: float = 2.0,
    hop_s: float = 1.0,
    pool: str = "median",
    **_,
) -> float:
    """A5: per-window flat curvature, robust pool across windows.

    Window length and hop are converted to token counts via the probe's
    ``frame_rate`` from ``cache.meta``.
    """
    fr = float(cache.meta.get("frame_rate", 100.0))
    w_tok = max(8, int(window_s * fr))
    h_tok = max(1, int(hop_s * fr))

    logits = cache.logits
    labels = cache.token_ids
    L = labels.shape[0]
    if L < w_tok:
        return fast_detect_analytic(cache)

    scores: list[float] = []
    for s in range(0, L - w_tok + 1, h_tok):
        sub = ProbeCache(
            token_ids=labels[s : s + w_tok],
            logits=logits[s : s + w_tok],
            codebook_of=cache.codebook_of[s : s + w_tok],
            meta=cache.meta,
        )
        scores.append(fast_detect_analytic(sub))

    if not scores:
        return fast_detect_analytic(cache)
    t = torch.tensor(scores)
    if pool == "mean":
        return float(t.mean())
    if pool == "median":
        return float(t.median())
    if pool == "max_minus_min":
        return float(t.max() - t.min())
    if pool == "max":
        return float(t.max())
    raise ValueError(f"unknown pool {pool!r}")


@register_scorer("audio_binoculars", sign=+1)
def audio_binoculars(
    cache: ProbeCache,
    *,
    performer_cache: Optional[ProbeCache] = None,
    eps: float = 1e-12,
    **_,
) -> float:
    """A6: ppl_observer / xent(observer || performer).

    Same math as Z6 but lives in the audio_specific module because the doc
    inventories it twice; runners use this name in configs.
    """
    if performer_cache is None:
        return fast_detect_analytic(cache)
    if performer_cache.token_ids.shape != cache.token_ids.shape:
        raise ValueError("observer/performer length mismatch")

    logits_obs = cache.logits.unsqueeze(0)
    logits_perf = performer_cache.logits.unsqueeze(0)
    labels = cache.token_ids.unsqueeze(0)

    lprobs_obs = torch.log_softmax(logits_obs, dim=-1)
    lprobs_perf = torch.log_softmax(logits_perf, dim=-1)
    probs_obs = lprobs_obs.exp()

    nll_obs = -lprobs_obs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1).mean()
    xent_op = -(probs_obs * lprobs_perf).sum(dim=-1).mean()
    ppl_obs = torch.exp(nll_obs)
    return float(ppl_obs / (xent_op + eps))


def sliding_window_trace(
    cache: ProbeCache,
    *,
    window_s: float = 2.0,
    hop_s: float = 0.25,
):
    """Return per-window curvature TRACE (no scalar pooling).

    Output dict:
      t_centers : [N_w] window centers in seconds
      flat      : [N_w] per-window analytic Fast-DetectGPT scalar
      per_cb    : [N_w, K] per-window per-codebook analytic curvature
      frame_rate: float

    For Mimi-SODA caches (frame_rate=100, K=8) this gives ~48 windows
    over a 12 s utterance at hop=0.25 s, w=2 s. The codebook-of map is
    preserved by simple slicing (it is arange(L)%K for round-robin probes).
    """
    fr = float(cache.meta.get("frame_rate", 100.0))
    K = int(cache.meta.get("num_codebooks", 8))
    w_tok = max(8, int(window_s * fr))
    h_tok = max(1, int(hop_s * fr))

    logits = cache.logits
    labels = cache.token_ids
    cb_of = cache.codebook_of
    L = labels.shape[0]

    starts = list(range(0, max(1, L - w_tok + 1), h_tok))
    if not starts:
        starts = [0]

    t_centers, flats, per_cbs = [], [], []
    for s in starts:
        e = min(s + w_tok, L)
        sub = ProbeCache(
            token_ids=labels[s:e],
            logits=logits[s:e],
            codebook_of=cb_of[s:e],
            meta=cache.meta,
        )
        t_centers.append(((s + e) / 2.0) / fr)
        flats.append(fast_detect_analytic(sub))
        cb_vec = _per_codebook_analytic(sub)
        if cb_vec.shape[0] < K:
            pad = torch.zeros(K - cb_vec.shape[0], dtype=cb_vec.dtype)
            cb_vec = torch.cat([cb_vec, pad])
        per_cbs.append(cb_vec[:K].cpu().numpy())

    import numpy as np
    return {
        "t_centers": np.asarray(t_centers, dtype=float),
        "flat": np.asarray(flats, dtype=float),
        "per_cb": np.asarray(per_cbs, dtype=float),
        "frame_rate": fr,
    }


sliding_window_trace.returns = "trace"
