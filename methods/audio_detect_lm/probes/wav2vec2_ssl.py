"""Probe speech representations from a pretrained Wav2Vec2 encoder."""
from __future__ import annotations

import torch

from . import register_probe
from .base import Probe, ProbeCache


@register_probe("wav2vec2-large")
class Wav2Vec2MaskedProbe(Probe):
    name = "wav2vec2-large"
    is_next_token = False
    frame_rate = 50.0
    num_codebooks = 1
    semantic_codebook = -1
    target_sample_rate = 16000

    def __init__(
        self,
        hf_id: str = "facebook/wav2vec2-large-960h",
        *,
        device: str = "cuda",
    ):
        super().__init__(device=device)
        from transformers import Wav2Vec2ForPreTraining, Wav2Vec2FeatureExtractor

        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(hf_id)
        try:
            self.model = Wav2Vec2ForPreTraining.from_pretrained(hf_id).to(device).eval()
            self._mode = "pretrain"
        except Exception:
            from transformers import Wav2Vec2Model

            self.model = Wav2Vec2Model.from_pretrained(hf_id).to(device).eval()
            self._mode = "feature"

    @torch.no_grad()
    def score(self, waveform: torch.Tensor) -> ProbeCache:
        x = waveform.to(self.device, dtype=torch.float32)
        if x.ndim > 1:
            x = x.squeeze()
        inputs = self.extractor(
            x.cpu().numpy(),
            sampling_rate=self.target_sample_rate,
            return_tensors="pt",
        ).to(self.device)

        if self._mode == "pretrain":
            out = self.model(**inputs)
            logits = out.projected_quantized_states  # [B, T, dim] — proxy for distribution
            token_ids = logits.argmax(dim=-1)[0]
            logits_seq = logits[0]
        else:
            out = self.model(**inputs)
            hidden = out.last_hidden_state[0]  # [T, H]
            logits_seq = hidden @ hidden.new_ones(hidden.shape[-1], 320) * 0.0  # placeholder
            token_ids = torch.zeros(hidden.shape[0], dtype=torch.long, device=hidden.device)

        L = token_ids.shape[0]
        codebook_of = torch.zeros(L, dtype=torch.long)
        return ProbeCache(
            token_ids=token_ids.cpu(),
            logits=logits_seq.float().cpu(),
            codebook_of=codebook_of,
            meta={
                "probe": self.name,
                "frame_rate": self.frame_rate,
                "num_codebooks": 1,
                "length_s": L / self.frame_rate,
                "counter_example": True,
                "mode": self._mode,
            },
        )

    def free(self) -> None:
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
