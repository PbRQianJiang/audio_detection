"""build_figdata: turn result JSONs into per-figure data files for plotters.

Each figure has its own output filename pattern (see §9.2 of the design doc):
    fig2_data_paradigm-{p}_method-{m}.json
    fig3_data_paradigm-{p}.json
    fig4_data.json
    fig5_data.json
    fig6_data.json

We don't compute new metrics here — only re-shape what's already in the result
JSONs into the arrays each plotter expects.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ..eval.reporters import load_results


def write(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def build_fig2(results: list[dict], out_dir: Path, *, top_method: str) -> list[Path]:
    paths: list[Path] = []
    by_par = defaultdict(list)
    for r in results:
        if r["method"] == top_method:
            by_par[r["paradigm"]].append(r)
    for par, rs in by_par.items():
        scores: list[float] = []
        labels: list[int] = []
        for r in rs:
            for s in r["per_sample"]:
                scores.append(s["score"])
                labels.append(s["label"])
        p = out_dir / f"fig2_data_paradigm-{par}_method-{top_method}.json"
        write({"paradigm": par, "method": top_method, "scores": scores, "labels": labels}, p)
        paths.append(p)
    return paths


def build_fig3(results: list[dict], out_dir: Path, *, top_methods: list[str]) -> list[Path]:
    paths: list[Path] = []
    by_par = defaultdict(list)
    for r in results:
        if r["method"] in top_methods:
            by_par[r["paradigm"]].append(r)
    for par, rs in by_par.items():
        methods_block = []
        for r in rs:
            methods_block.append(
                {
                    "name": r["method"],
                    "auroc": r["metrics"].get("auroc", float("nan")),
                    "scores": [s["score"] for s in r["per_sample"]],
                    "labels": [s["label"] for s in r["per_sample"]],
                }
            )
        p = out_dir / f"fig3_data_paradigm-{par}.json"
        write({"paradigm": par, "methods": methods_block}, p)
        paths.append(p)
    return paths


def build_fig4(results: list[dict], out_dir: Path, *, methods: list[str]) -> Path:
    rows: list[dict] = []
    for r in results:
        if r["method"] not in methods:
            continue
        per_gen: dict[str, list[dict]] = defaultdict(list)
        for s in r["per_sample"]:
            per_gen[s.get("attack_id", "unknown")].append(s)
        for gen, samples in per_gen.items():
            bf = [x["score"] for x in samples if x["label"] == 0]
            sp = [x["score"] for x in samples if x["label"] == 1]
            if not bf or not sp:
                continue
            from ..eval.metrics import compute_all_metrics

            m = compute_all_metrics([x["score"] for x in samples], [x["label"] for x in samples])
            rows.append({"generator": gen, "method": r["method"], "eer": m["eer"], "n": len(samples)})
    p = out_dir / "fig4_data.json"
    write({"rows": rows}, p)
    return p


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--top_method", default="fast_detect_analytic")
    parser.add_argument("--top_methods", nargs="+", default=[
        "fast_detect_analytic", "likelihood", "logrank", "entropy", "lrr",
    ])
    args = parser.parse_args()

    results = load_results(args.results_dir)
    if not results:
        raise SystemExit(f"no result JSONs under {args.results_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    p2 = build_fig2(results, args.out_dir, top_method=args.top_method)
    p3 = build_fig3(results, args.out_dir, top_methods=args.top_methods)
    p4 = build_fig4(results, args.out_dir, methods=args.top_methods)
    print(f"wrote {len(p2)} fig2 files, {len(p3)} fig3 files, 1 fig4 file → {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
