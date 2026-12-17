"""Result schema validator test."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from audio_detect_lm.eval.reporters import (
    SCHEMA_VERSION,
    aggregate_table,
    load_results,
    make_result,
    validate_result,
    write_result,
)


def _build(method="m", paradigm="p", eer=0.1, auroc=0.9):
    return make_result(
        run_name="t",
        probe="soda-135m",
        dataset="d",
        paradigm=paradigm,
        fraction=0.005,
        seed=42,
        method=method,
        method_kwargs={},
        metrics={"eer": eer, "auroc": auroc},
        per_sample=[{"file_name": "x.wav", "label": 0, "score": 0.0}],
    )


def test_schema_validates():
    r = _build()
    validate_result(r)
    assert r["schema_version"] == SCHEMA_VERSION


def test_missing_metric_raises():
    r = _build()
    del r["metrics"]["auroc"]
    with pytest.raises(ValueError):
        validate_result(r)


def test_round_trip_and_aggregate(tmp_path: Path):
    rs = [_build(method="a", paradigm="p1", eer=0.1),
          _build(method="b", paradigm="p1", eer=0.05),
          _build(method="a", paradigm="p2", eer=0.2)]
    for i, r in enumerate(rs):
        write_result(r, tmp_path / f"{i}.json")

    loaded = load_results(tmp_path)
    assert len(loaded) == 3

    pivot = aggregate_table(loaded, rows="method", cols="paradigm", metric="eer")
    assert pivot.loc["a", "p1"] == pytest.approx(0.1)
    assert pivot.loc["b", "p1"] == pytest.approx(0.05)
