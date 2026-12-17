"""META_TRAIN holdout: 200 paired samples reserved from ASVspoof2019-LA train.

Used to fit Z9 BSpline witness (AdaDetectGPT) and A2 learned-weights. By
construction these file_names are *removed* from every test protocol (see
data.protocols._drop_meta_train).

Determinism rule (§3.1):
    META_TRAIN = sorted(df_asv19[df_asv19.split=="train"].file_name)[:META_TRAIN_N*2]

We lazily build the file_name list the first time it is requested, and cache
it as a frozenset on the module.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

META_TRAIN_N: int = 200
_CACHE: dict[str, frozenset[str]] = {}


class _MetaTrainView:
    """Dict-like view: ``META_TRAIN_FILE_NAMES["asvspoof2019_la"] -> frozenset``.

    The set is empty until :func:`register_meta_train_source` has been called
    with the ASV19 protocol CSV. This lazy loading lets pure-import tests
    (e.g. ``test_sampling_determinism``) succeed without dataset files on disk.
    """

    def get(self, source_dataset: str) -> frozenset[str]:
        return _CACHE.get(source_dataset, frozenset())

    def __getitem__(self, source_dataset: str) -> frozenset[str]:
        return _CACHE.get(source_dataset, frozenset())

    def __contains__(self, source_dataset: str) -> bool:
        return source_dataset in _CACHE

    def __repr__(self) -> str:
        return f"_MetaTrainView({ {k: len(v) for k, v in _CACHE.items()} })"


META_TRAIN_FILE_NAMES = _MetaTrainView()


def register_meta_train_source(
    source_dataset: str,
    protocol_csv: str | Path,
    *,
    train_split_value: str = "train",
    n_per_class: int = META_TRAIN_N,
) -> frozenset[str]:
    """Build and cache the META_TRAIN file_name set for a dataset.

    ``protocol_csv`` must have at least ``file_name`` and ``label`` columns and
    SHOULD have a ``split`` column (otherwise we infer ``train`` rows by
    file-name prefix for ASVspoof2019-LA).
    """
    df = pd.read_csv(protocol_csv)
    if "file_name" not in df.columns or "label" not in df.columns:
        raise ValueError(f"meta-train source {protocol_csv} missing file_name/label")

    if "split" in df.columns:
        train = df[df["split"] == train_split_value]
    elif source_dataset == "asvspoof2019_la":
        train = df[df["file_name"].str.contains("_T_", regex=False)]
        if len(train) == 0:
            train = df.head(n_per_class * 4)
    else:
        train = df.head(n_per_class * 4)

    train = train.copy()
    train["file_name"] = train["file_name"].astype(str)
    train = train.sort_values("file_name", kind="mergesort")

    bf = train[train["label"].isin(["bonafide", "real", "genuine", "0", 0])]
    sp = train[~train.index.isin(bf.index)]
    bf_head = bf.head(n_per_class)["file_name"].tolist()
    sp_head = sp.head(n_per_class)["file_name"].tolist()

    held = frozenset(bf_head + sp_head)
    _CACHE[source_dataset] = held
    return held


def all_held_file_names() -> set[str]:
    out: set[str] = set()
    for v in _CACHE.values():
        out |= set(v)
    return out


def reset_meta_train() -> None:
    """For tests."""
    _CACHE.clear()


def assert_disjoint_with(test_file_names: Iterable[str]) -> None:
    """Raise if any test file name lives in any registered META_TRAIN set."""
    held = all_held_file_names()
    bad = set(test_file_names) & held
    if bad:
        raise AssertionError(f"META_TRAIN leak: {len(bad)} test rows are in held set; e.g. {sorted(bad)[:5]}")
