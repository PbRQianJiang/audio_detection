"""EchoFake (HF: EchoFake/EchoFake) parquet → unified protocol + wav extraction.

EchoFake is a TTS+replay deepfake speech corpus. The data ship as parquet files
where each row carries audio bytes inline (no on-disk wav). To plug it into the
existing pipeline (which loads wavs by ``file_name``), we extract the bytes to
``out_wav_dir`` once and produce a CSV with the unified schema in
``data.protocols.STANDARD_COLS``.

Splits (from the dataset README):
- train, dev:        seen TTS engines  (SpeechT5, XTTS-v2, StyleTTS2, F5-TTS,
                                        LLaSA, OpenAudio-S1-mini)
                     + standard replay rigs  (MacBook Pro 14, iPad Mini 7)
- closed_set_eval:   same TTS engines, different speakers/rooms
- open_set_eval:     novel TTS engines (IndexTTS, CosyVoice2, FireRedTTS,
                                        OpenVoice-V2, MaskGCT)
                     + novel replay rigs (Xiaomi 13 Ultra, Edifier MR4)

Labels (4 classes, mapped to the binary unified label):
  bonafide / replay_bonafide  -> bonafide
  fake / replay_fake          -> spoofed
"""
from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .protocols import LABEL_BONAFIDE, LABEL_SPOOFED, STANDARD_COLS

ECHOFAKE_LABEL_TO_BINARY = {
    "bonafide": LABEL_BONAFIDE,
    "replay_bonafide": LABEL_BONAFIDE,
    "fake": LABEL_SPOOFED,
    "replay_fake": LABEL_SPOOFED,
}

PARADIGM_BY_LABEL_REPLAY = {
    ("fake", False): "codec_lm_or_diffusion_tts",
    ("replay_fake", True): "replay_tts",
    ("bonafide", False): "real",
    ("replay_bonafide", True): "replay_real",
}


def _meta_columns() -> list[str]:
    return ["utt_id", "label", "source", "synthesis_details", "replay_details"]


def load_metadata(parquet_dir: str | Path, split: str) -> pd.DataFrame:
    """Read all parquet shards for one split, returning metadata only (no audio)."""
    parquet_dir = Path(parquet_dir)
    files = sorted(parquet_dir.glob(f"{split}-*.parquet"))
    files = [f for f in files if not f.name.endswith(".partial")]
    if not files:
        raise FileNotFoundError(f"no parquet shards for split={split} in {parquet_dir}")
    parts = [pq.read_table(f, columns=_meta_columns()).to_pandas() for f in files]
    df = pd.concat(parts, ignore_index=True)
    df["split"] = split
    df["syn_model"] = df["synthesis_details"].map(lambda d: (d or {}).get("model") or "")
    df["replay_player"] = df["replay_details"].map(lambda d: (d or {}).get("player") or "")
    df["is_replay"] = df["label"].str.startswith("replay_")
    return df


def stratified_sample(
    df: pd.DataFrame,
    seed: int = 42,
    *,
    per_cell_target: int = 2,
    total_target: int = 100,
) -> pd.DataFrame:
    """Per (split, label, syn_model, replay_player) cell take 2-3 rows,
    then trim/extend to ``total_target`` deterministically.

    The strategy: enumerate non-empty cells, take ``per_cell_target`` from each
    in a stable order; if we exceed the target, drop from largest cells; if we
    fall short, top up by iterating cells in round-robin order.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    # Cell key: bonafide cells have NaN syn_model; replay cells encode device.
    df["cell"] = list(zip(df["split"], df["label"], df["syn_model"], df["replay_player"]))

    picks: list[pd.DataFrame] = []
    for cell, sub in df.groupby("cell", sort=True, observed=True):
        sub = sub.sort_values("utt_id").reset_index(drop=True)
        n_take = min(per_cell_target, len(sub))
        idx = rng.permutation(len(sub))[:n_take]
        picks.append(sub.iloc[idx])
    cell_df = pd.concat(picks, ignore_index=True)

    if len(cell_df) > total_target:
        # Trim from cells with > 1 row, in reverse cell-size order.
        sizes = cell_df.groupby("cell").size().sort_values(ascending=False)
        for cell, _sz in sizes.items():
            if len(cell_df) <= total_target:
                break
            mask = cell_df["cell"] == cell
            if mask.sum() > 1:
                drop_idx = cell_df[mask].index[-1]
                cell_df = cell_df.drop(index=drop_idx)
    elif len(cell_df) < total_target:
        # Top up by round-robin across cells with remaining capacity.
        remaining = df.merge(cell_df[["utt_id"]], on="utt_id", how="left", indicator=True)
        remaining = remaining[remaining["_merge"] == "left_only"].drop(columns=["_merge"])
        remaining = remaining.sort_values("utt_id").reset_index(drop=True)
        n_extra = total_target - len(cell_df)
        extra_idx = rng.permutation(len(remaining))[:n_extra]
        cell_df = pd.concat([cell_df, remaining.iloc[extra_idx]], ignore_index=True)

    return cell_df.drop(columns=["cell"]).sort_values("utt_id").reset_index(drop=True)


def extract_audio_bytes(
    parquet_dir: str | Path,
    split: str,
    target_utt_ids: set[str],
    out_wav_dir: str | Path,
    sample_rate_check: int = 16000,
) -> dict[str, str]:
    """Walk the parquet shards once and dump the audio bytes for selected utts.

    The schema's ``path`` column is a struct ``{bytes, path}`` with the original
    filename in ``path`` (e.g. ``common_voice_en_19727584.mp3``). We write each
    selected sample to ``out_wav_dir/{split}/{utt_id}.wav`` (decoded + 16 kHz
    mono via librosa to keep downstream loaders happy).
    """
    import librosa
    import soundfile as sf

    parquet_dir = Path(parquet_dir)
    out_wav_dir = Path(out_wav_dir)
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(parquet_dir.glob(f"{split}-*.parquet"))
    files = [f for f in files if not f.name.endswith(".partial")]

    written: dict[str, str] = {}
    pending = set(target_utt_ids)
    for f in files:
        if not pending:
            break
        tbl = pq.read_table(f, columns=["utt_id", "path"])
        df = tbl.to_pandas()
        for _, row in df.iterrows():
            uid = str(row["utt_id"])
            if uid not in pending:
                continue
            audio_struct = row["path"]
            if not isinstance(audio_struct, dict):
                continue
            blob = audio_struct.get("bytes")
            if not blob:
                continue
            arr, sr = librosa.load(io.BytesIO(blob), sr=sample_rate_check, mono=True)
            out_p = out_wav_dir / f"{uid}.wav"
            sf.write(out_p, arr, sr, subtype="PCM_16")
            written[uid] = str(out_p)
            pending.discard(uid)
    if pending:
        print(f"[extract_audio_bytes] WARNING: {len(pending)} utt_ids not found in shards (likely partial parquet); first 3: {list(pending)[:3]}")
    return written


def to_unified_protocol(
    sample_df: pd.DataFrame,
    wav_path_by_utt: dict[str, str],
    paradigm_default: str = "echofake",
) -> pd.DataFrame:
    """Convert the sampled metadata + wav paths into a STANDARD_COLS DataFrame."""
    rows = []
    for _, r in sample_df.iterrows():
        uid = str(r["utt_id"])
        if uid not in wav_path_by_utt:
            continue
        bin_label = ECHOFAKE_LABEL_TO_BINARY[r["label"]]
        rows.append({
            "file_name": wav_path_by_utt[uid],
            "label": bin_label,
            "attack_id": r["syn_model"] or "bonafide",
            "speaker_id": "unknown",
            "language": "en",
            "paradigm": paradigm_default,
            "source_dataset": "echofake",
            "codec": "raw",
            "source_lm": r["syn_model"] or "bonafide",
            "compression": "raw",
            "split": r["split"],
            # ===== EchoFake-specific extra columns kept for the report =====
            "echofake_label": r["label"],          # bonafide / fake / replay_*
            "syn_model": r["syn_model"] or "",
            "replay_player": r["replay_player"] or "",
            "is_replay": bool(r["is_replay"]),
            "utt_id": uid,
        })
    out = pd.DataFrame(rows)
    # STANDARD_COLS first, then echofake extras
    cols = STANDARD_COLS + ["echofake_label", "syn_model", "replay_player", "is_replay", "utt_id"]
    return out[cols]
