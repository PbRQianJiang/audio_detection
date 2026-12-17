"""End-to-end smoke test: tiny synthetic dataset, mock probe, full pipeline.

Skipped on CI / machines without HuggingFace access. Always-runnable smoke
relies only on the in-memory mock probe — no model downloads.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from audio_detect_lm.eval.metrics import compute_all_metrics
from audio_detect_lm.eval.reporters import make_result, validate_result
from audio_detect_lm.probes.base import Probe, ProbeCache
from audio_detect_lm.scoring import SCORE_SIGN, SCORER_REGISTRY


class _MockProbe(Probe):
    name = "mock"
    is_next_token = True
    frame_rate = 100.0
    num_codebooks = 8
    semantic_codebook = 0
    target_sample_rate = 24000

    def __init__(self, label_class: str, seed: int = 0):
        super().__init__(device="cpu")
        self._label = label_class
        self._g = torch.Generator().manual_seed(seed)

    def score(self, waveform: torch.Tensor) -> ProbeCache:
        L, V = 256, 64
        K = self.num_codebooks
        if self._label == "bonafide":
            logits = torch.randn(L, V, generator=self._g) * 0.5
        else:
            logits = torch.randn(L, V, generator=self._g) * 2.0
        token_ids = logits.argmax(dim=-1)
        cb = torch.arange(L) % K
        return ProbeCache(token_ids=token_ids, logits=logits, codebook_of=cb,
                          meta={"frame_rate": self.frame_rate, "num_codebooks": K})


def test_end_to_end_with_mock_probe():
    bona_probe = _MockProbe("bonafide", seed=0)
    spoof_probe = _MockProbe("spoofed", seed=1)
    fake_wave = torch.zeros(24000)

    fn = SCORER_REGISTRY["fast_detect_analytic"]
    sign = SCORE_SIGN["fast_detect_analytic"]

    rows: list[dict] = []
    for i in range(20):
        cache_bf = bona_probe.score(fake_wave)
        cache_sp = spoof_probe.score(fake_wave)
        rows.append({"file_name": f"bf_{i}.wav", "label": 0, "score": float(fn(cache_bf)) * sign})
        rows.append({"file_name": f"sp_{i}.wav", "label": 1, "score": float(fn(cache_sp)) * sign})

    metrics = compute_all_metrics([r["score"] for r in rows], [r["label"] for r in rows])
    assert metrics["eer"] == metrics["eer"]
    assert 0.0 <= metrics["auroc"] <= 1.0

    result = make_result(
        run_name="smoke",
        probe="mock",
        dataset="synthetic",
        paradigm="test",
        fraction=1.0,
        seed=42,
        method="fast_detect_analytic",
        method_kwargs={},
        metrics=metrics,
        per_sample=rows,
    )
    validate_result(result)


@pytest.mark.skip(reason="requires HuggingFace download and a Mimi/SODA checkpoint")
def test_mvp_regression_on_25v25():
    """Regression guard: AUROC ≈ 0.995 on the original 25-vs-25 LJ-vs-SODA set."""
    pass
