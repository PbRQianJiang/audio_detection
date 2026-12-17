"""Deterministic stratified subsampling with the nesting invariant.

Key invariant (tested in tests/test_sampling_determinism.py):
    For any f1 < f2, set(stratified_subsample(df, f1)) ⊂ set(stratified_subsample(df, f2)).

Achieved by: for each stratum, sort by file_name, then take a deterministic
permutation seeded by ``seed``, then take a prefix whose length scales with
``fraction``. The same permutation is reused for every fraction.
"""
from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np
import pandas as pd

from .protocols import LABEL_BONAFIDE, LABEL_SPOOFED


def _stratum_seed(base_seed: int, key: tuple) -> int:
    """Per-stratum seed = hash(base_seed, key)."""
    h = hashlib.sha256()
    h.update(base_seed.to_bytes(8, "big", signed=False))
    for part in key:
        h.update(b"\x00")
        h.update(str(part).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "big", signed=False) % (2**32 - 1)


def _stable_permutation(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(n)


def stratified_subsample(
    df: pd.DataFrame,
    fraction: float,
    strata_cols: Sequence[str],
    seed: int = 42,
    *,
    target_n: int | None = None,
    balance_classes: bool = True,
    min_per_stratum: int = 1,
) -> pd.DataFrame:
    """Return a strict, deterministic subset of ``df``.

    Behavior
    --------
    - Sorts ``df`` by ``file_name`` first (deterministic baseline).
    - For each stratum (cartesian product of ``strata_cols``):
        * Computes a permutation seeded with ``hash(seed, stratum_key)``.
        * Takes the prefix of length ``ceil(fraction * |stratum|)`` OR
          ``ceil(target_n / num_strata)`` if ``target_n`` is given.
        * Floor at ``min_per_stratum``.
    - If ``balance_classes``, post-processes within-stratum to enforce
      |bonafide| ≈ |spoofed| (taking ``min(n_bonafide, n_spoofed)`` from each).

    The nesting invariant holds because the same permutation is used for every
    fraction; the only thing that changes is the prefix length.
    """
    if not (0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if target_n is not None and target_n <= 0:
        raise ValueError(f"target_n must be > 0, got {target_n}")

    df = df.sort_values("file_name", kind="mergesort").reset_index(drop=True)

    if not strata_cols:
        strata_cols = ["paradigm"]

    strata_keys = list(df.groupby(list(strata_cols), sort=True, observed=True).groups.keys())
    num_strata = max(1, len(strata_keys))

    out_parts: list[pd.DataFrame] = []
    for key, sub in df.groupby(list(strata_cols), sort=True, observed=True):
        sub = sub.reset_index(drop=True)
        n = len(sub)
        if n == 0:
            continue
        key_t = key if isinstance(key, tuple) else (key,)
        perm = _stable_permutation(n, _stratum_seed(seed, key_t))

        if target_n is not None:
            k = max(min_per_stratum, int(np.ceil(target_n / num_strata)))
        else:
            k = max(min_per_stratum, int(np.ceil(fraction * n)))
        k = min(k, n)
        picked = sub.iloc[perm[:k]].copy()

        if balance_classes:
            picked = _balance_within(picked, perm, sub)

        out_parts.append(picked)

    out = pd.concat(out_parts, ignore_index=True) if out_parts else df.iloc[0:0]
    out = out.sort_values("file_name", kind="mergesort").reset_index(drop=True)
    return out


def _balance_within(picked: pd.DataFrame, perm: np.ndarray, full_stratum: pd.DataFrame) -> pd.DataFrame:
    """Enforce 1:1 bonafide:spoofed inside the picked subset.

    If the natural prefix is unbalanced, walk further into the same permutation
    to top up the minority class. Preserves nesting because we walk the *same*
    permutation in the same direction.
    """
    bf = picked[picked["label"] == LABEL_BONAFIDE]
    sp = picked[picked["label"] == LABEL_SPOOFED]
    target = min(len(bf), len(sp))

    if target == 0:
        full_bf = full_stratum[full_stratum["label"] == LABEL_BONAFIDE]
        full_sp = full_stratum[full_stratum["label"] == LABEL_SPOOFED]
        if len(full_bf) == 0 or len(full_sp) == 0:
            return picked
        target = min(len(full_bf), len(full_sp), max(len(picked) // 2, 1))

    needed_bf = target - len(bf)
    needed_sp = target - len(sp)

    if needed_bf <= 0 and needed_sp <= 0:
        bf_keep = bf.iloc[:target]
        sp_keep = sp.iloc[:target]
        return pd.concat([bf_keep, sp_keep], ignore_index=True)

    cur_idx = set(picked.index.tolist())
    extra: list[pd.DataFrame] = []
    for i in perm:
        row = full_stratum.iloc[int(i)]
        if int(i) in cur_idx:
            continue
        if needed_bf > 0 and row["label"] == LABEL_BONAFIDE:
            extra.append(full_stratum.iloc[[int(i)]])
            cur_idx.add(int(i))
            needed_bf -= 1
        elif needed_sp > 0 and row["label"] == LABEL_SPOOFED:
            extra.append(full_stratum.iloc[[int(i)]])
            cur_idx.add(int(i))
            needed_sp -= 1
        if needed_bf <= 0 and needed_sp <= 0:
            break

    combined = pd.concat([picked, *extra], ignore_index=True)
    bf = combined[combined["label"] == LABEL_BONAFIDE]
    sp = combined[combined["label"] == LABEL_SPOOFED]
    target = min(len(bf), len(sp))
    return pd.concat([bf.iloc[:target], sp.iloc[:target]], ignore_index=True)


def assert_nested(small: pd.DataFrame, large: pd.DataFrame) -> None:
    s = set(small["file_name"])
    l = set(large["file_name"])
    if not s.issubset(l):
        missing = sorted(s - l)[:5]
        raise AssertionError(f"nesting violated: {len(s - l)} files in small not in large; e.g. {missing}")
