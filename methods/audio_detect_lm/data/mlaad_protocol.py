"""Build the MLAAD subset protocol CSV (5 languages × 1k bonafide + 1k spoofed).

This is the only protocol we generate ourselves (§3.7). The other 6 datasets
ship with CSVs at ``methods/audio_baselines/speech_df_arena-main/protocol_files/``.

The function walks each language's bonafide source (LibriTTS / AISHELL-3 /
Common Voice de/fr/es), picks ``target_per_lang_per_class`` rows after
speaker dedup and exclusion lists, then pairs with the same count of
MLAAD-spoofed rows stratified by ``tts_engine``.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .protocols import LABEL_BONAFIDE, LABEL_SPOOFED, STANDARD_COLS

SUPPORTED_LANGS: tuple[str, ...] = ("en", "zh", "de", "fr", "es")


def _scan_mlaad_spoof(mlaad_root: Path, lang: str) -> pd.DataFrame:
    """Walk MLAAD/<lang>/<tts_engine>/*.wav and return a DataFrame.

    MLAAD v5 layout:  <root>/<lang>/<tts_engine>/<spk_or_anon>/<utt>.wav
    """
    rows: list[dict[str, str]] = []
    lang_dir = mlaad_root / lang
    if not lang_dir.is_dir():
        return pd.DataFrame(columns=STANDARD_COLS)
    for engine_dir in sorted(p for p in lang_dir.iterdir() if p.is_dir()):
        for wav in sorted(engine_dir.rglob("*.wav")):
            rows.append(
                {
                    "file_name": str(wav),
                    "label": LABEL_SPOOFED,
                    "attack_id": engine_dir.name,
                    "speaker_id": wav.parent.name,
                    "language": lang,
                    "paradigm": "multilingual_tts",
                    "source_dataset": "mlaad-spoof",
                    "codec": "raw",
                    "source_lm": "unknown",
                    "compression": "raw",
                    "split": "eval",
                }
            )
    return pd.DataFrame(rows, columns=STANDARD_COLS)


def _scan_libritts_bonafide(root: Path, exclude_speakers: set[str]) -> pd.DataFrame:
    """LibriTTS train-clean-100 layout: <root>/<spk>/<book>/<utt>.wav."""
    rows: list[dict[str, str]] = []
    if not root.is_dir():
        return pd.DataFrame(columns=STANDARD_COLS)
    for spk_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if spk_dir.name in exclude_speakers:
            continue
        for wav in sorted(spk_dir.rglob("*.wav")):
            rows.append(
                {
                    "file_name": str(wav),
                    "label": LABEL_BONAFIDE,
                    "attack_id": "bonafide",
                    "speaker_id": spk_dir.name,
                    "language": "en",
                    "paradigm": "multilingual_tts",
                    "source_dataset": "libritts",
                    "codec": "raw",
                    "source_lm": "unknown",
                    "compression": "raw",
                    "split": "eval",
                }
            )
    return pd.DataFrame(rows, columns=STANDARD_COLS)


def _scan_aishell3_bonafide(root: Path, exclude_speakers: set[str]) -> pd.DataFrame:
    """AISHELL-3 layout: <root>/train/wav/<spk>/<utt>.wav (or test/wav/...)."""
    rows: list[dict[str, str]] = []
    if not root.is_dir():
        return pd.DataFrame(columns=STANDARD_COLS)
    for wav in sorted(root.rglob("*.wav")):
        spk = wav.parent.name
        if spk in exclude_speakers:
            continue
        rows.append(
            {
                "file_name": str(wav),
                "label": LABEL_BONAFIDE,
                "attack_id": "bonafide",
                "speaker_id": spk,
                "language": "zh",
                "paradigm": "multilingual_tts",
                "source_dataset": "aishell3",
                "codec": "raw",
                "source_lm": "unknown",
                "compression": "raw",
                "split": "eval",
            }
        )
    return pd.DataFrame(rows, columns=STANDARD_COLS)


def _scan_cv_bonafide(root: Path, lang: str) -> pd.DataFrame:
    """Common Voice v11 layout: <root>/<lang>/validated.tsv + clips/*.mp3."""
    tsv = root / "validated.tsv"
    if not tsv.is_file():
        tsv_alt = root / lang / "validated.tsv"
        if tsv_alt.is_file():
            tsv = tsv_alt
        else:
            return pd.DataFrame(columns=STANDARD_COLS)
    df = pd.read_csv(tsv, sep="\t")
    needed = {"client_id", "path", "up_votes", "down_votes"}
    missing = needed - set(df.columns)
    if missing:
        return pd.DataFrame(columns=STANDARD_COLS)
    df = df[(df["up_votes"] >= 2) & (df["down_votes"] == 0)]
    df = df.drop_duplicates(subset=["client_id"])
    df = df.sort_values("client_id", kind="mergesort").reset_index(drop=True)

    clips_dir = tsv.parent / "clips"
    rows: list[dict[str, str]] = []
    for _, r in df.iterrows():
        wav = clips_dir / str(r["path"])
        rows.append(
            {
                "file_name": str(wav),
                "label": LABEL_BONAFIDE,
                "attack_id": "bonafide",
                "speaker_id": str(r["client_id"]),
                "language": lang,
                "paradigm": "multilingual_tts",
                "source_dataset": "commonvoice",
                "codec": "raw",
                "source_lm": "unknown",
                "compression": "raw",
                "split": "eval",
            }
        )
    return pd.DataFrame(rows, columns=STANDARD_COLS)


def _stratified_take(
    df: pd.DataFrame, stratum_col: str, n_total: int, seed: int
) -> pd.DataFrame:
    if len(df) == 0:
        return df
    rng = np.random.default_rng(seed)
    groups = sorted(df[stratum_col].unique())
    per = max(1, n_total // max(1, len(groups)))
    parts: list[pd.DataFrame] = []
    for g in groups:
        sub = df[df[stratum_col] == g].sort_values("file_name", kind="mergesort").reset_index(drop=True)
        if len(sub) == 0:
            continue
        perm = rng.permutation(len(sub))
        parts.append(sub.iloc[perm[:per]])
    out = pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0]
    return out.head(n_total).reset_index(drop=True)


def build_mlaad_protocol(
    mlaad_root: str | Path,
    libritts_root: str | Path,
    aishell3_root: str | Path,
    commonvoice_roots: dict[str, str | Path],
    out_csv: str | Path,
    *,
    target_per_lang_per_class: int = 1000,
    seed: int = 42,
    exclude_speakers: Optional[dict[str, set[str]]] = None,
    languages: tuple[str, ...] = SUPPORTED_LANGS,
) -> pd.DataFrame:
    """Build the MLAAD subset protocol and write ``out_csv``.

    Layout assumptions: see _scan_* helpers above. If a source directory is
    missing, that language is silently skipped (the caller can detect missing
    rows by inspecting the returned DataFrame).
    """
    mlaad_root = Path(mlaad_root)
    libritts_root = Path(libritts_root)
    aishell3_root = Path(aishell3_root)
    excl = exclude_speakers or {}

    out_parts: list[pd.DataFrame] = []
    for lang in languages:
        spoof = _scan_mlaad_spoof(mlaad_root, lang)
        spoof = _stratified_take(spoof, "attack_id", target_per_lang_per_class, seed)

        if lang == "en":
            bona = _scan_libritts_bonafide(libritts_root, excl.get("en", set()))
        elif lang == "zh":
            bona = _scan_aishell3_bonafide(aishell3_root, excl.get("zh", set()))
        else:
            cv_root = commonvoice_roots.get(lang)
            bona = _scan_cv_bonafide(Path(cv_root), lang) if cv_root else pd.DataFrame(columns=STANDARD_COLS)
        bona = _stratified_take(bona, "speaker_id", target_per_lang_per_class, seed + 1)

        n = min(len(bona), len(spoof), target_per_lang_per_class)
        if n == 0:
            continue
        out_parts.append(pd.concat([bona.head(n), spoof.head(n)], ignore_index=True))

    out = pd.concat(out_parts, ignore_index=True) if out_parts else pd.DataFrame(columns=STANDARD_COLS)
    out = out.sort_values(["language", "label", "file_name"], kind="mergesort").reset_index(drop=True)

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False, quoting=csv.QUOTE_MINIMAL)
    return out
