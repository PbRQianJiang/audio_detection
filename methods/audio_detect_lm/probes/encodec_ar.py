"""EncodecARProbe: EnCodec / proxy AR head over a single codebook stream.

XTTS-v2 and the open VALL-E re-implementations expose autoregressive heads
that predict the next mel/codec token. The exact API differs per checkpoint;
this probe is written defensively with a single forward-pass extraction path
that callers can override via ``custom_forward``.

EnCodec's RVQ structure is different from Mimi (4 or 8 codebooks at 75 Hz).
For methods that need semantic-codebook isolation (A2/A3/A4) we either use
the lowest-indexed EnCodec codebook as a semantic proxy (controlled by
``semantic_codebook``) or skip those scorers — caller's responsibility.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch

from . import register_probe
from .base import Probe, ProbeCache


@register_probe("encodec-ar")
class EncodecARProbe(Probe):
    name = "encodec-ar"
    is_next_token = True
    frame_rate = 75.0
    num_codebooks = 4
    semantic_codebook = 0
    target_sample_rate = 24000

    def __init__(
        self,
        hf_id: str,
        *,
        fallback_hf_id: Optional[str] = None,
        dtype: str = "float16",
        device: str = "cuda",
        custom_forward: Optional[Callable] = None,
    ):
        super().__init__(device=device)
        from transformers import AutoModel, AutoTokenizer

        torch_dtype = getattr(torch, dtype)
        last_err: Exception | None = None
        for hid in (hf_id, fallback_hf_id):
            if hid is None:
                continue
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(hid, trust_remote_code=True)
                self.model = (
                    AutoModel.from_pretrained(hid, torch_dtype=torch_dtype, trust_remote_code=True)
                    .to(device)
                    .eval()
                )
                self.hf_id = hid
                break
            except Exception as e:
                last_err = e
                continue
        else:
            raise RuntimeError(f"failed to load EnCodec-AR probe (last error: {last_err})")

        self._custom_forward = custom_forward

    @torch.no_grad()
    def score(self, waveform: torch.Tensor) -> ProbeCache:
        if self._custom_forward is None:
            raise NotImplementedError(
                "EncodecARProbe requires a model-specific `custom_forward(self, waveform) -> "
                "(token_ids[L], logits[L, V])` because XTTS / VALL-E re-impls do not share a "
                "unified API. See docs/method_cards/encodec_ar.md for examples."
            )
        token_ids, logits = self._custom_forward(self, waveform.to(self.device))
        token_ids = token_ids.cpu()
        logits = logits.float().cpu()
        L = token_ids.shape[0]
        codebook_of = torch.arange(L) % self.num_codebooks
        return ProbeCache(
            token_ids=token_ids,
            logits=logits,
            codebook_of=codebook_of,
            meta={
                "probe": self.name,
                "frame_rate": self.frame_rate,
                "num_codebooks": self.num_codebooks,
                "length_s": L / max(self.frame_rate, 1.0),
                "hf_id": self.hf_id,
            },
        )

    def free(self) -> None:
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
