"""F2–F6 plot builders. Read pre-saved figure data JSON, never re-score.

The runners write a small JSON next to each result file containing exactly the
arrays a figure needs (e.g. ``{"scores": [...], "labels": [...]}``). These
plotters consume those and produce PNG / PDF panels. This lets the figure-
generation pipeline be deterministic and replayable without re-running probes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def fig2_score_histograms(data_files: Sequence[str | Path], out_path: str | Path) -> Path:
    """F2: 4-panel KDE histogram of human vs AI scores per paradigm."""
    n = len(data_files)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3), sharey=True)
    if n == 1:
        axes = [axes]
    for ax, fp in zip(axes, data_files):
        d = _load(fp)
        scores = np.asarray(d["scores"], dtype=float)
        labels = np.asarray(d["labels"], dtype=int)
        bins = 40
        ax.hist(scores[labels == 0], bins=bins, alpha=0.55, label="bonafide", density=True)
        ax.hist(scores[labels == 1], bins=bins, alpha=0.55, label="spoofed", density=True)
        ax.set_title(d.get("paradigm", ""))
        ax.set_xlabel("score")
        ax.legend(fontsize=8)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def fig3_roc_overlay(data_files: Sequence[str | Path], out_path: str | Path) -> Path:
    """F3: 4-panel ROC overlay of top-K methods per paradigm."""
    from sklearn.metrics import roc_curve

    n = len(data_files)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.5), sharey=True)
    if n == 1:
        axes = [axes]
    for ax, fp in zip(axes, data_files):
        d = _load(fp)
        for m in d.get("methods", []):
            fpr, tpr, _ = roc_curve(m["labels"], m["scores"])
            ax.plot(fpr, tpr, label=f"{m['name']} (AUC={m.get('auroc', 0):.3f})", linewidth=1.2)
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.7)
        ax.set_title(d.get("paradigm", ""))
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.legend(fontsize=7)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def fig4_per_generator_bubble(data_file: str | Path, out_path: str | Path) -> Path:
    """F4: per-generator EER bubble. bubble size ∝ #samples, color = method."""
    d = _load(data_file)
    rows = d["rows"]  # [{"generator": str, "method": str, "eer": float, "n": int}, ...]
    methods = sorted({r["method"] for r in rows})
    generators = sorted({r["generator"] for r in rows})
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(max(6, len(generators) * 0.6), 4))
    for mi, m in enumerate(methods):
        sub = [r for r in rows if r["method"] == m]
        x = [generators.index(r["generator"]) for r in sub]
        y = [r["eer"] * 100 for r in sub]
        s = [max(8, np.sqrt(r["n"]) * 2) for r in sub]
        ax.scatter(x, y, s=s, label=m, alpha=0.7, color=cmap(mi))
    ax.set_xticks(range(len(generators)))
    ax.set_xticklabels(generators, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("EER (%)")
    ax.set_xlabel("generator")
    ax.legend(fontsize=8, loc="best")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def fig5_pilot_vs_full(data_file: str | Path, out_path: str | Path) -> Path:
    """F5: per-method EER vs data fraction."""
    d = _load(data_file)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for m in d["methods"]:
        ax.plot(m["fractions"], [v * 100 for v in m["eer"]], marker="o", label=m["name"])
    ax.set_xscale("log")
    ax.set_xlabel("data fraction")
    ax.set_ylabel("EER (%)")
    ax.legend(fontsize=8)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def fig6_efficiency(data_file: str | Path, out_path: str | Path) -> Path:
    """F6: inference cost vs EER scatter, marker by supervised/zero-shot."""
    d = _load(data_file)
    rows = d["rows"]
    fig, ax = plt.subplots(figsize=(5, 4))
    for r in rows:
        marker = "o" if r.get("kind") == "zero_shot" else "s"
        ax.scatter(r["flops_per_utt"], r["eer"] * 100, marker=marker, s=60, alpha=0.8)
        ax.annotate(r["name"], (r["flops_per_utt"], r["eer"] * 100), fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("FLOPs / utterance (log)")
    ax.set_ylabel("EER (%)")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path
