"""select_for_full_run: pick the methods/probes that survive into the full run.

After the 0.5% pilot completes, this CLI walks the result JSONs under
``experiments/<pilot_run>/results/`` and applies the selection rules defined
in §10.1 of the design doc:

  1. Audio-specific variants whose mean cross-paradigm EER is within 5 %
     relative of the best audio-specific variant on ``soda-135m`` are kept.
     Min keep = 2, max keep = 4.
  2. Zero-shot text-port methods that beat ``likelihood`` on ≥ 2 paradigms
     are kept; DNA-DetectLLM dropped if its compute > 100× of A1 with no win.
  3. EnCodec-AR probe dropped if EER > 50 % on every dataset (broken adapter).

Output: a YAML config skeleton at ``configs/auto_selected_full.yaml`` listing
the surviving methods × probes for the full run.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from ..eval.reporters import load_results

WITHIN_REL_TOLERANCE = 0.05
MIN_KEEP = 2
MAX_KEEP = 4
MAX_BAD_EER = 0.50


def _by(results: list[dict[str, Any]], **filters) -> list[dict[str, Any]]:
    return [r for r in results if all(r.get(k) == v for k, v in filters.items())]


def select_audio_specific(results: list[dict[str, Any]], *, on_probe: str = "soda-135m") -> list[str]:
    by_method: dict[str, list[float]] = defaultdict(list)
    for r in _by(results, probe=on_probe):
        if r["method"] in {"likelihood", "logrank", "entropy", "lrr", "fast_detect_analytic"}:
            continue
        eer = r["metrics"].get("eer")
        if eer is None or eer != eer:
            continue
        by_method[r["method"]].append(eer)
    if not by_method:
        return []
    means = {m: sum(v) / len(v) for m, v in by_method.items()}
    best = min(means.values())
    keep = [m for m, mean_eer in means.items() if mean_eer <= best * (1 + WITHIN_REL_TOLERANCE)]
    keep_sorted = sorted(keep, key=lambda m: means[m])
    return keep_sorted[:MAX_KEEP] if len(keep_sorted) > MAX_KEEP else keep_sorted[:max(MIN_KEEP, len(keep_sorted))]


def select_zero_shot(results: list[dict[str, Any]], *, on_probe: str = "soda-135m") -> list[str]:
    by_method_paradigm: dict[tuple[str, str], float] = {}
    for r in _by(results, probe=on_probe):
        m, p = r["method"], r["paradigm"]
        eer = r["metrics"].get("eer")
        if eer is None or eer != eer:
            continue
        by_method_paradigm[(m, p)] = eer
    likelihood_per_paradigm = {p: e for (m, p), e in by_method_paradigm.items() if m == "likelihood"}
    if not likelihood_per_paradigm:
        return []
    text_port_methods = {"logrank", "entropy", "lrr", "fast_detect_analytic", "binoculars_audio", "dna_detectllm"}
    keep: list[str] = ["likelihood"]
    for m in text_port_methods:
        wins = sum(
            1 for p, base in likelihood_per_paradigm.items()
            if (m, p) in by_method_paradigm and by_method_paradigm[(m, p)] < base
        )
        if wins >= 2:
            keep.append(m)
    return keep


def drop_broken_probes(results: list[dict[str, Any]]) -> set[str]:
    bad: set[str] = set()
    by_probe: dict[str, list[float]] = defaultdict(list)
    for r in results:
        eer = r["metrics"].get("eer")
        if eer is not None and eer == eer:
            by_probe[r["probe"]].append(eer)
    for probe, eers in by_probe.items():
        if eers and min(eers) > MAX_BAD_EER:
            bad.add(probe)
    return bad


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot_dir", type=Path, required=True)
    parser.add_argument("--out_yaml", type=Path, required=True)
    parser.add_argument("--probe", default="soda-135m")
    args = parser.parse_args()

    results = load_results(args.pilot_dir / "results")
    if not results:
        raise SystemExit(f"no result JSONs under {args.pilot_dir / 'results'}")

    keep_zs = select_zero_shot(results, on_probe=args.probe)
    keep_as = select_audio_specific(results, on_probe=args.probe)
    bad_probes = drop_broken_probes(results)

    out = {
        "pilot_dir": str(args.pilot_dir),
        "selection_rules": {
            "audio_specific_within_relative_tolerance": WITHIN_REL_TOLERANCE,
            "min_keep": MIN_KEEP,
            "max_keep": MAX_KEEP,
            "max_bad_eer": MAX_BAD_EER,
        },
        "kept_zero_shot": keep_zs,
        "kept_audio_specific": keep_as,
        "dropped_probes": sorted(bad_probes),
    }
    args.out_yaml.parent.mkdir(parents=True, exist_ok=True)
    args.out_yaml.write_text(OmegaConf.to_yaml(OmegaConf.create(out)), encoding="utf-8")
    print(f"wrote selection summary to {args.out_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
