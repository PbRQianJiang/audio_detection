"""Registry for speech scoring functions."""
from __future__ import annotations

from typing import Callable

SCORER_REGISTRY: dict[str, Callable] = {}
SCORE_SIGN: dict[str, int] = {}


def register_scorer(name: str, sign: int = 1):
    if sign not in (-1, 1):
        raise ValueError("sign must be +1 or -1")

    def deco(fn: Callable) -> Callable:
        SCORER_REGISTRY[name] = fn
        SCORE_SIGN[name] = sign
        return fn
    return deco


from . import audio_specific  # noqa: E402,F401

__all__ = ["SCORER_REGISTRY", "SCORE_SIGN", "register_scorer"]
