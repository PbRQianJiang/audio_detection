"""Sampling determinism and nesting invariant tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from audio_detect_lm.data.sampling import assert_nested, stratified_subsample


def _toy_df(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "file_name": [f"u{i:05d}.wav" for i in range(n)],
            "label": np.where(rng.random(n) < 0.5, "bonafide", "spoofed"),
            "attack_id": rng.choice(["A01", "A02", "A03", "A04"], size=n),
            "split": "eval",
        }
    )


def test_seed_determinism():
    df = _toy_df()
    a = stratified_subsample(df, fraction=0.05, strata_cols=["attack_id"], seed=42)
    b = stratified_subsample(df, fraction=0.05, strata_cols=["attack_id"], seed=42)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_nesting_invariant():
    df = _toy_df()
    f1 = stratified_subsample(df, fraction=0.005, strata_cols=["attack_id"], seed=42)
    f5 = stratified_subsample(df, fraction=0.05, strata_cols=["attack_id"], seed=42)
    f25 = stratified_subsample(df, fraction=0.25, strata_cols=["attack_id"], seed=42)
    f100 = stratified_subsample(df, fraction=1.0, strata_cols=["attack_id"], seed=42)

    assert_nested(f1, f5)
    assert_nested(f5, f25)
    assert_nested(f25, f100)


def test_class_balance_within_subset():
    df = _toy_df(n=1200)
    out = stratified_subsample(df, fraction=0.10, strata_cols=["attack_id"], seed=7, balance_classes=True)
    bf = (out["label"] == "bonafide").sum()
    sp = (out["label"] == "spoofed").sum()
    assert abs(bf - sp) <= 4, f"|bf-sp| = {abs(bf - sp)} too large"


def test_target_n_overrides_fraction():
    df = _toy_df(n=2000)
    out = stratified_subsample(df, fraction=0.50, strata_cols=["attack_id"], seed=42, target_n=200)
    assert len(out) <= 220, f"target_n=200 overshot: {len(out)}"


if __name__ == "__main__":
    pytest.main([__file__, "-x", "-q"])
