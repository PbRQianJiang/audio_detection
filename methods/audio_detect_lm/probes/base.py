"""Probe abstraction: next-token audio LM + (optionally) a codec.

All probes return a :class:`ProbeCache` dataclass that bundles everything the
scoring layer needs:
    - token_ids:   LongTensor [L]   the tokens being predicted
    - logits:      FloatTensor [L, V] the predictive distribution at each position
                    (logits, not log-probs; the scorers softmax themselves)
    - codebook_of: LongTensor [L]   codebook index of each token (or all 0 if N/A)
    - meta:        dict             any extra info (frame_rate, length_s, ...)

The Probe is intentionally stateless w.r.t. inputs; it owns the model weights
and the tokenizer/codec. The runner caches ProbeCache to disk per utterance.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class ProbeCache:
    token_ids: torch.Tensor
    logits: torch.Tensor
    codebook_of: torch.Tensor
    meta: dict = field(default_factory=dict)

    def to(self, device: str | torch.device) -> "ProbeCache":
        return ProbeCache(
            token_ids=self.token_ids.to(device),
            logits=self.logits.to(device),
            codebook_of=self.codebook_of.to(device),
            meta=self.meta,
        )

    @property
    def length(self) -> int:
        return int(self.token_ids.shape[0])


class Probe(ABC):
    """Common interface for next-token audio LMs and the SSL counter-example."""

    name: str = "abstract"
    is_next_token: bool = True
    frame_rate: float = 0.0
    num_codebooks: int = 1
    semantic_codebook: int = -1
    target_sample_rate: int = 24000

    def __init__(self, device: str = "cuda"):
        self.device = device

    @abstractmethod
    def score(self, waveform: torch.Tensor) -> ProbeCache:
        """Run waveform → token_ids+logits in a single pass.

        ``waveform`` is a 1-D float32 tensor at ``self.target_sample_rate``.
        """

    def free(self) -> None:
        """Release any GPU memory (override if the probe holds large weights)."""

    def codebook_of_position(self, position: int) -> int:
        if self.num_codebooks <= 1:
            return 0
        return position % self.num_codebooks
