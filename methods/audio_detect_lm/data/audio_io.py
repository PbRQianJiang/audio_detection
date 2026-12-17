"""Audio I/O: load waveforms at any sample rate, with on-the-fly resampling.

Mimi expects 24 kHz mono; SSL probes (Wav2Vec2 / WavLM) expect 16 kHz mono.
We keep the API minimal and rely on librosa+soundfile for format coverage.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def load_wave(path: str | Path, target_sr: int, *, mono: bool = True) -> torch.Tensor:
    """Load an audio file as a float32 mono tensor at ``target_sr`` Hz.

    Uses librosa for resampling (kaiser_best) so behavior is reproducible
    across formats (.wav / .flac / .mp3 / .ogg / .m4a).
    """
    import librosa

    x, _ = librosa.load(str(path), sr=target_sr, mono=mono)
    if x.dtype != np.float32:
        x = x.astype(np.float32, copy=False)
    return torch.from_numpy(x)


def waveform_duration_s(x: torch.Tensor, sr: int) -> float:
    return float(x.shape[-1]) / float(sr)


def trim_or_pad(x: torch.Tensor, length: int) -> torch.Tensor:
    """Pad with zeros or truncate to exactly ``length`` samples (last dim)."""
    n = x.shape[-1]
    if n == length:
        return x
    if n > length:
        return x[..., :length]
    pad = torch.zeros(*x.shape[:-1], length - n, dtype=x.dtype, device=x.device)
    return torch.cat([x, pad], dim=-1)
