"""JSON result schema + per-table aggregators.

A result file is written below the configured output root:
    <OUTPUT_ROOT>/results/<probe>/<dataset>/<method>.json

Schema (v1):
{
  "schema_version": "1.0",
  "run_name": "...",
  "probe": "soda-135m",
  "dataset": "asvspoof2019_la",
  "paradigm": "classic_tts_vc",
  "fraction": 0.005,
  "seed": 42,
  "method": "fast_detect_analytic",
  "method_kwargs": {...},
  "metrics": {eer: ..., auroc: ..., ...},
  "per_sample": [{"file_name": ..., "label": 0/1, "score": ..., "attack_id": ...}, ...],
  "created_at": "ISO8601",
  "git_commit": "..."
}
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

SCHEMA_VERSION = "1.0"


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, timeout=2
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def make_result(
    *,
    run_name: str,
    probe: str,
    dataset: str,
    paradigm: str,
    fraction: float,
    seed: int,
    method: str,
    method_kwargs: dict[str, Any],
    metrics: dict[str, float],
    per_sample: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_name": run_name,
        "probe": probe,
        "dataset": dataset,
        "paradigm": paradigm,
        "fraction": fraction,
        "seed": seed,
        "method": method,
        "method_kwargs": method_kwargs,
        "metrics": metrics,
        "per_sample": list(per_sample),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
    }


def write_result(result: dict[str, Any], out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return out_path


def load_results(root: str | Path) -> list[dict[str, Any]]:
    root = Path(root)
    results: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*.json")):
        try:
            with p.open("r", encoding="utf-8") as f:
                results.append(json.load(f))
        except json.JSONDecodeError:
            continue
    return results


def aggregate_table(
    results: Sequence[dict[str, Any]],
    *,
    rows: str = "method",
    cols: str = "paradigm",
    metric: str = "eer",
) -> pd.DataFrame:
    rec: list[dict[str, Any]] = []
    for r in results:
        rec.append(
            {
                "method": r["method"],
                "probe": r["probe"],
                "dataset": r["dataset"],
                "paradigm": r["paradigm"],
                "fraction": r["fraction"],
                "value": r["metrics"].get(metric, float("nan")),
            }
        )
    df = pd.DataFrame(rec)
    if df.empty:
        return df
    pivot = df.pivot_table(index=rows, columns=cols, values="value", aggfunc="mean")
    return pivot


def validate_result(result: dict[str, Any]) -> None:
    required = {
        "schema_version", "run_name", "probe", "dataset", "paradigm",
        "fraction", "seed", "method", "metrics", "per_sample",
    }
    missing = required - set(result.keys())
    if missing:
        raise ValueError(f"missing keys: {missing}")
    if result["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema_version {result['schema_version']} != {SCHEMA_VERSION}")
    if not isinstance(result["metrics"], dict):
        raise TypeError("metrics must be a dict")
    for k in ("eer", "auroc"):
        if k not in result["metrics"]:
            raise ValueError(f"required metric {k} missing")
