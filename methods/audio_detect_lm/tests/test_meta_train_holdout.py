"""META_TRAIN holdout: assert that registered held file_names never leak.

We register an ASV19 protocol, then load any normalized protocol and check
that the held file_names are NOT present in the test set.
"""
from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import pytest

from audio_detect_lm.data import meta_train as mt
from audio_detect_lm.data.protocols import normalize_protocol


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


@pytest.fixture(autouse=True)
def _reset_meta_train():
    mt.reset_meta_train()
    yield
    mt.reset_meta_train()


def test_register_and_disjoint(tmp_path):
    csv_path = tmp_path / "asv19.csv"
    rows = []
    for i in range(50):
        rows.append({"file_name": f"/x/LA_T_{i:07d}.flac", "label": "bonafide", "split": "train"})
    for i in range(50):
        rows.append({"file_name": f"/x/LA_T_{i + 1000:07d}.flac", "label": "spoof", "split": "train"})
    for i in range(20):
        rows.append({"file_name": f"/x/LA_E_{i:07d}.flac", "label": "bonafide", "split": "eval"})
    for i in range(20):
        rows.append({"file_name": f"/x/LA_E_{i + 5000:07d}.flac", "label": "spoof", "split": "eval"})
    _write_csv(csv_path, rows)

    held = mt.register_meta_train_source("asvspoof2019_la", csv_path, n_per_class=10)
    assert len(held) == 20

    df = normalize_protocol(csv_path, source_dataset="asvspoof2019_la", paradigm="classic_tts_vc")
    test_set = set(df["file_name"])
    assert held.isdisjoint(test_set), f"META_TRAIN leak: {held & test_set}"
