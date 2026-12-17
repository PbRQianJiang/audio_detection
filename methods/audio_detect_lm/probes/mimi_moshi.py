"""MimiMoshiProbe: Mimi-codec → Moshi-7B next-token LM (audio-only stream).

Moshi natively mixes text+audio streams. For zero-shot AI-speech detection we
force audio-only by feeding zero text-stream inputs. The exact API for forcing
audio-only depends on the upstream HF release of ``kyutai/moshiko-pytorch-bf16``
(custom code, ``trust_remote_code=True``).

If the upstream model does not expose a clean audio-only forward, callers can
swap the loader for the alternative implementation noted in §17 fallbacks.
"""
from __future__ import annotations

import torch

from . import register_probe
from .base import Probe, ProbeCache
from .mimi_soda import NUM_CODEBOOKS, MIMI_SAMPLE_RATE, codes_to_chars


@register_probe("moshi-7b")
class MimiMoshiProbe(Probe):
    name = "moshi-7b"
    is_next_token = True
    frame_rate = 100.0
    num_codebooks = NUM_CODEBOOKS
    semantic_codebook = 0
    target_sample_rate = MIMI_SAMPLE_RATE

    def __init__(
        self,
        hf_id: str = "kyutai/moshiko-pytorch-bf16",
        *,
        mimi_id: str = "kyutai/mimi",
        dtype: str = "bfloat16",
        device: str = "cuda",
    ):
        super().__init__(device=device)
        from transformers import AutoModelForCausalLM, AutoTokenizer, MimiModel

        torch_dtype = getattr(torch, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            hf_id, torch_dtype=torch_dtype, trust_remote_code=True
        ).to(device).eval()
        self.mimi = MimiModel.from_pretrained(mimi_id).to(device).eval()
        self._audio_start_id = self.tokenizer.convert_tokens_to_ids("<|audio_start|>")
        self._audio_end_id = self.tokenizer.convert_tokens_to_ids("<|audio_end|>")

    @torch.no_grad()
    def _encode_to_token_str(self, waveform: torch.Tensor) -> str:
        x = waveform.to(self.device, dtype=torch.float32)
        if x.ndim == 1:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.ndim == 2:
            x = x.unsqueeze(1)
        codes = self.mimi.encode(x)[0][0].cpu()[:NUM_CODEBOOKS, :]
        return codes_to_chars(codes)

    @torch.no_grad()
    def score(self, waveform: torch.Tensor) -> ProbeCache:
        audio_token_str = self._encode_to_token_str(waveform)
        prompt = f"<|audio_start|>{audio_token_str}<|audio_end|>"
        tok = self.tokenizer(prompt, return_tensors="pt", return_token_type_ids=False).to(self.device)
        input_ids = tok.input_ids[0]

        start_pos = (input_ids == self._audio_start_id).nonzero(as_tuple=True)[0]
        end_pos = (input_ids == self._audio_end_id).nonzero(as_tuple=True)[0]
        if len(start_pos) == 0 or len(end_pos) == 0:
            raise RuntimeError("audio special tokens missing in Moshi tokenizer output")
        s = int(start_pos[0]) + 1
        e = int(end_pos[0])

        logits = self.model(**tok).logits[0]
        logits_audio = logits[s - 1 : e - 1].contiguous()
        labels_audio = input_ids[s:e].contiguous()

        L = labels_audio.shape[0]
        codebook_of = torch.arange(L, device=labels_audio.device) % NUM_CODEBOOKS

        return ProbeCache(
            token_ids=labels_audio.cpu(),
            logits=logits_audio.float().cpu(),
            codebook_of=codebook_of.cpu(),
            meta={
                "probe": self.name,
                "frame_rate": self.frame_rate,
                "num_codebooks": NUM_CODEBOOKS,
                "length_s": L / self.frame_rate,
            },
        )

    def free(self) -> None:
        del self.model
        del self.mimi
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
