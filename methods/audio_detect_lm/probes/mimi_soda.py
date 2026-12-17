"""Probe speech with the Mimi codec and an autoregressive SODA model."""
from __future__ import annotations

import numpy as np
import torch

from . import register_probe
from .base import Probe, ProbeCache

UNICODE_OFFSET = 0xE000
NUM_CODEBOOKS = 8
CODEBOOK_SIZE = 2048
MIMI_SAMPLE_RATE = 24000


def codes_to_chars(codes: np.ndarray | torch.Tensor) -> str:
    if isinstance(codes, torch.Tensor):
        codes = codes.cpu().numpy()
    codes = codes.copy()
    for i in range(codes.shape[0]):
        codes[i] += UNICODE_OFFSET + i * CODEBOOK_SIZE
    flat = codes.T.reshape(-1)
    return "".join(chr(int(c)) for c in flat)


@register_probe("soda-135m")
class MimiSodaProbe(Probe):
    name = "soda-135m"
    is_next_token = True
    frame_rate = 100.0  # 12.5 Hz × 8 codebooks
    num_codebooks = NUM_CODEBOOKS
    semantic_codebook = 0
    target_sample_rate = MIMI_SAMPLE_RATE

    def __init__(
        self,
        model_path: str,
        *,
        mimi_id: str = "kyutai/mimi",
        dtype: str = "float32",
        device: str = "cuda",
    ):
        super().__init__(device=device)
        from transformers import AutoModelForCausalLM, AutoTokenizer, MimiModel

        torch_dtype = getattr(torch, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch_dtype, trust_remote_code=True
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
        if not audio_token_str:
            raise RuntimeError("Mimi produced an empty token sequence (audio too short?)")

        prompt = f"<|audio_start|>{audio_token_str}<|audio_end|>"
        tok = self.tokenizer(prompt, return_tensors="pt", return_token_type_ids=False).to(self.device)
        input_ids = tok.input_ids[0]

        start_pos = (input_ids == self._audio_start_id).nonzero(as_tuple=True)[0]
        end_pos = (input_ids == self._audio_end_id).nonzero(as_tuple=True)[0]
        if len(start_pos) == 0 or len(end_pos) == 0:
            raise RuntimeError("audio special tokens missing after tokenization")
        s = int(start_pos[0]) + 1
        e = int(end_pos[0])
        if e <= s:
            raise RuntimeError("audio span empty")

        logits = self.model(**tok).logits[0]  # [seq, V]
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
