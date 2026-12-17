"""Probe registry: next-token audio LMs and the Wav2Vec2 SSL counter-example."""
from __future__ import annotations

from .base import Probe

PROBE_REGISTRY: dict[str, type[Probe]] = {}


def register_probe(name: str):
    def deco(cls: type[Probe]) -> type[Probe]:
        PROBE_REGISTRY[name] = cls
        return cls
    return deco


def build_probe(name: str, **kwargs) -> Probe:
    """Construct a probe by name. Imports the concrete probe module lazily.

    We do NOT import probe modules at package import time because they pull
    transformers / heavy model code that may not be installed in every env
    (e.g. analysis-only environments running the runners' aggregators).
    """
    _ensure_probe_modules_loaded()
    if name not in PROBE_REGISTRY:
        raise KeyError(f"unknown probe '{name}'; registered: {sorted(PROBE_REGISTRY)}")
    return PROBE_REGISTRY[name](**kwargs)


def _ensure_probe_modules_loaded() -> None:
    from importlib import import_module

    for mod in ("mimi_soda", "mimi_moshi", "encodec_ar", "wav2vec2_ssl"):
        try:
            import_module(f"{__name__}.{mod}")
        except Exception:
            pass


__all__ = ["Probe", "PROBE_REGISTRY", "register_probe", "build_probe"]
