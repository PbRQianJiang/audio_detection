"""Protocol CSV loading + normalization to unified schema.

The 7 datasets ship with very different protocol formats (some with attack_id,
some not; some with split markers, some not). We normalize them all to a single
schema so downstream sampling and scoring can ignore dataset-specific quirks.

Standard schema:
    file_name, label, attack_id, speaker_id, language, paradigm,
    source_dataset, codec, source_lm, compression, split

Missing columns are filled with "unknown".
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd

STANDARD_COLS: list[str] = [
    "file_name",
    "label",
    "attack_id",
    "speaker_id",
    "language",
    "paradigm",
    "source_dataset",
    "codec",
    "source_lm",
    "compression",
    "split",
]

LABEL_BONAFIDE = "bonafide"
LABEL_SPOOFED = "spoofed"

_LABEL_ALIASES: dict[str, str] = {
    "bonafide": LABEL_BONAFIDE,
    "real": LABEL_BONAFIDE,
    "genuine": LABEL_BONAFIDE,
    "0": LABEL_BONAFIDE,
    "spoof": LABEL_SPOOFED,
    "spoofed": LABEL_SPOOFED,
    "fake": LABEL_SPOOFED,
    "1": LABEL_SPOOFED,
}


def _canon_label(s: str) -> str:
    s = str(s).strip().lower()
    if s not in _LABEL_ALIASES:
        raise ValueError(f"unknown label value: {s!r}")
    return _LABEL_ALIASES[s]


def _ensure_cols(df: pd.DataFrame, defaults: dict[str, str]) -> pd.DataFrame:
    for col in STANDARD_COLS:
        if col not in df.columns:
            df[col] = defaults.get(col, "unknown")
    return df[STANDARD_COLS].copy()


def _infer_asv19_split(file_name: str) -> str:
    name = Path(file_name).stem
    if "_T_" in name or name.startswith("LA_T"):
        return "train"
    if "_D_" in name or name.startswith("LA_D"):
        return "dev"
    if "_E_" in name or name.startswith("LA_E"):
        return "eval"
    return "unknown"


def _infer_asv21_codec(file_name: str) -> str:
    name = Path(file_name).stem.lower()
    for tag in ("a07", "a08", "a09", "a10", "a11", "a12", "a13"):
        if tag in name:
            return tag
    return "unknown"


def _infer_compression(file_name: str) -> str:
    suf = Path(file_name).suffix.lower().lstrip(".")
    if suf in ("mp3", "m4a", "ogg", "opus", "aac"):
        return suf
    return "raw"


def _infer_codecfake_codec(file_name: str) -> str:
    m = re.search(r"/([Cc]\d+)/", str(file_name))
    return m.group(1).upper() if m else "unknown"


def _infer_speaker(file_name: str, source: str) -> str:
    name = Path(file_name).stem
    if source == "asvspoof2019_la":
        parts = name.split("_")
        if len(parts) >= 3:
            return parts[2]
    if source == "in_the_wild":
        return "unknown"
    return "unknown"


def normalize_protocol(
    csv_path: str | Path,
    source_dataset: str,
    paradigm: str,
    *,
    language: str = "en",
    extra_overrides: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Load a raw protocol CSV and return a DataFrame with STANDARD_COLS.

    Parameters
    ----------
    csv_path : path to a CSV that has at least ``file_name`` and ``label`` columns.
    source_dataset : tag stamped into the ``source_dataset`` column.
    paradigm : paradigm tag; one of {classic_tts_vc, telephony_codec, compression,
        codec_lm, diffusion, real_world, multilingual_tts}.
    language : default language for the dataset (ISO 639-1). MLAAD overrides this
        per-row in build_mlaad_protocol.
    extra_overrides : per-column constants to stamp (e.g. ``{"split": "eval"}``).
    """
    df = pd.read_csv(csv_path)
    if "file_name" not in df.columns or "label" not in df.columns:
        raise ValueError(f"protocol {csv_path} missing file_name/label columns")

    df = df.copy()
    df["label"] = df["label"].map(_canon_label)
    df["source_dataset"] = source_dataset
    df["paradigm"] = paradigm
    df["language"] = df.get("language", pd.Series([language] * len(df))).fillna(language)

    if source_dataset == "asvspoof2019_la":
        df["split"] = df["file_name"].map(_infer_asv19_split)
        df["speaker_id"] = df["file_name"].map(lambda fn: _infer_speaker(fn, source_dataset))
        df["attack_id"] = df.get("attack_id", pd.Series(["unknown"] * len(df)))
        df["codec"] = "raw"
        df["compression"] = "raw"
    elif source_dataset == "asvspoof2021_la":
        df["codec"] = df["file_name"].map(_infer_asv21_codec)
        df["compression"] = "raw"
        df["split"] = "eval"
    elif source_dataset == "asvspoof2021_df":
        df["compression"] = df["file_name"].map(_infer_compression)
        df["codec"] = "raw"
        df["split"] = "eval"
    elif source_dataset == "codecfake":
        df["codec"] = df["file_name"].map(_infer_codecfake_codec)
        df["split"] = "eval"
    elif source_dataset in ("dfadd", "in_the_wild"):
        df["split"] = "eval"

    df = _ensure_cols(df, defaults={})

    if extra_overrides:
        for k, v in extra_overrides.items():
            df[k] = v

    df["label"] = df["label"].map(_canon_label)
    df = _drop_meta_train(df, source_dataset)
    df = df.reset_index(drop=True)
    return df


def _drop_meta_train(df: pd.DataFrame, source_dataset: str) -> pd.DataFrame:
    """Filter out the META_TRAIN holdout rows so they never leak into test sets.

    Implemented here to enforce the §3.1 invariant centrally. Imported lazily
    to avoid a circular import at module load time.
    """
    from .meta_train import META_TRAIN_FILE_NAMES

    held = META_TRAIN_FILE_NAMES.get(source_dataset)
    if not held:
        return df
    return df[~df["file_name"].isin(held)]


def load_normalized(
    csv_path: str | Path,
    source_dataset: str,
    paradigm: str,
    **kwargs,
) -> pd.DataFrame:
    """Convenience wrapper. Identical to ``normalize_protocol`` for now."""
    return normalize_protocol(csv_path, source_dataset, paradigm, **kwargs)


def assert_disjoint(dfs: Iterable[pd.DataFrame]) -> None:
    seen: set[str] = set()
    for df in dfs:
        names = set(df["file_name"])
        overlap = names & seen
        if overlap:
            raise AssertionError(f"file_name overlap across protocols: {sorted(overlap)[:5]}")
        seen |= names
