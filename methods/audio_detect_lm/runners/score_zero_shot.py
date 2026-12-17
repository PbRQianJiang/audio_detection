"""score_zero_shot: the main runner.

Pipeline (per (probe, dataset) pair):
  1. Load + normalize protocol CSV → optional stratified subsample
  2. For each utterance: load wave → probe.score → write ProbeCache to disk
  3. For each method in config: load caches → call SCORER_REGISTRY[name] → score
  4. compute_all_metrics on (scores, labels) → write per-method JSON to results/

Caches are addressed by (probe, dataset, fraction, seed, file_id) so that
re-runs hit the cache and only re-score. fraction nesting (0.005 ⊂ 0.05 ⊂ 1.0)
means the small cache is automatically reused by larger runs.

Config: OmegaConf YAML; CLI overrides via dotted-path.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from ..data import audio_io
from ..data.protocols import normalize_protocol
from ..data.sampling import stratified_subsample
from ..eval import metrics as _eval_metrics
from ..eval import reporters
from ..probes import build_probe
from ..probes.base import ProbeCache
from ..scoring import SCORE_SIGN, SCORER_REGISTRY


def _file_id(file_name: str) -> str:
    return hashlib.sha1(file_name.encode("utf-8")).hexdigest()[:16]


def _cache_path(root: Path, probe: str, dataset: str, fraction: float, seed: int, fname: str) -> Path:
    return (
        root / probe / f"{dataset}_f{fraction:.4f}_s{seed}" / f"{_file_id(fname)}.pt"
    )


def _load_or_compute_cache(
    probe,
    waveform: torch.Tensor,
    cache_p: Path,
    *,
    reuse: bool,
) -> ProbeCache:
    if reuse and cache_p.is_file():
        loaded = torch.load(cache_p, map_location="cpu", weights_only=False)
        return ProbeCache(**loaded) if isinstance(loaded, dict) else loaded
    cache = probe.score(waveform)
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "token_ids": cache.token_ids,
            "logits": cache.logits,
            "codebook_of": cache.codebook_of,
            "meta": cache.meta,
        },
        cache_p,
    )
    return cache


def run(cfg: Any) -> dict[str, Path]:
    """Execute one zero-shot pass and return paths of written result JSONs."""
    seed = int(cfg.seed)
    fraction = float(cfg.data_fraction)
    out_root = Path(cfg.output_dir)
    cache_root = Path(cfg.cache.dir)
    reuse_cache = bool(cfg.cache.get("reuse", True))

    written: dict[str, Path] = {}

    for ds_cfg in cfg.datasets:
        df = normalize_protocol(
            ds_cfg.protocol_csv,
            source_dataset=ds_cfg.name,
            paradigm=ds_cfg.paradigm,
            language=ds_cfg.get("language", "en"),
        )
        strata = list(ds_cfg.sample_strategy.get("strata", []))
        target_n = ds_cfg.sample_strategy.get("target_n", None)
        df = stratified_subsample(
            df,
            fraction=fraction,
            strata_cols=strata,
            seed=seed,
            target_n=target_n,
            balance_classes=bool(cfg.get("balance_classes", True)),
        )

        for probe_cfg in cfg.probes:
            probe_name = probe_cfg.name
            probe_kwargs = {k: v for k, v in probe_cfg.items() if k not in ("name", "cls", "counter_example")}
            probe = build_probe(probe_name, device=cfg.device, **probe_kwargs)

            file_to_cache: dict[str, ProbeCache] = {}
            for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{probe_name}/{ds_cfg.name}"):
                fname = str(row["file_name"])
                cache_p = _cache_path(cache_root, probe_name, ds_cfg.name, fraction, seed, fname)
                try:
                    wav = audio_io.load_wave(fname, target_sr=probe.target_sample_rate)
                except FileNotFoundError:
                    continue
                cache = _load_or_compute_cache(probe, wav, cache_p, reuse=reuse_cache)
                file_to_cache[fname] = cache

            for m_cfg in list(cfg.methods.zero_shot) + list(cfg.methods.audio_specific):
                m_name = m_cfg["name"]
                fn_name = m_cfg.get("fn", m_name).split(".")[-1]
                if fn_name not in SCORER_REGISTRY:
                    continue
                fn = SCORER_REGISTRY[fn_name]
                kwargs = {k: v for k, v in m_cfg.items() if k not in ("name", "fn")}

                rows: list[dict[str, Any]] = []
                for _, row in df.iterrows():
                    fname = str(row["file_name"])
                    if fname not in file_to_cache:
                        continue
                    raw = float(fn(file_to_cache[fname], **kwargs))
                    score = raw * SCORE_SIGN.get(fn_name, 1)
                    label = 0 if row["label"] == "bonafide" else 1
                    rows.append({
                        "file_name": fname,
                        "label": label,
                        "score": score,
                        "attack_id": str(row.get("attack_id", "unknown")),
                    })

                if not rows:
                    continue
                metrics_dict = _eval_metrics.compute_all_metrics(
                    [r["score"] for r in rows],
                    [r["label"] for r in rows],
                )
                result = reporters.make_result(
                    run_name=str(cfg.run_name),
                    probe=probe_name,
                    dataset=ds_cfg.name,
                    paradigm=ds_cfg.paradigm,
                    fraction=fraction,
                    seed=seed,
                    method=m_name,
                    method_kwargs=dict(kwargs),
                    metrics=metrics_dict,
                    per_sample=rows,
                )
                out_path = out_root / "results" / probe_name / ds_cfg.name / f"{m_name}.json"
                reporters.write_result(result, out_path)
                written[f"{probe_name}/{ds_cfg.name}/{m_name}"] = out_path

            probe.free()

    return written


def parse_overrides(args: list[str]) -> list[str]:
    """Pass-through to OmegaConf.from_cli (already supports a=b).

    We accept ``key=value`` pairs and let OmegaConf resolve dotted paths.
    """
    return [a for a in args if "=" in a]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parsed, rest = parser.parse_known_args()

    from omegaconf import OmegaConf

    cfg = OmegaConf.load(parsed.config)
    if rest:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(parse_overrides(rest)))

    written = run(cfg)
    print(f"wrote {len(written)} result JSONs under {Path(cfg.output_dir) / 'results'}")


if __name__ == "__main__":
    sys.exit(main() or 0)
