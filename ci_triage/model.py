"""The shipped model: scores every line of a log by how likely it is to explain the failure."""
from functools import cache
from pathlib import Path

import numpy as np

from .linear import features
from .metrics import ranking

WEIGHTS = Path(__file__).parent / "weights.npz"


def save(model) -> None:
    # Plain arrays instead of a pickle: safe to load, and not tied to one scikit-learn version.
    np.savez_compressed(WEIGHTS, coef=model.coef_[0].astype(np.float32), bias=model.intercept_.astype(np.float32))


@cache
def _weights():
    with np.load(WEIGHTS) as stored:
        return stored["coef"], stored["bias"]


def scores(lines: list[str]) -> np.ndarray:
    coef, bias = _weights()
    return 1 / (1 + np.exp(-(features(lines) @ coef + bias)))


def excerpt(line_scores, tail: int = 100, limit: int = 200) -> list[int]:
    """What Gemini reads: the last lines, plus the model's best lines with 2 either side."""
    n = len(line_scores)
    chosen = set(range(max(0, n - tail), n))
    for line in ranking(line_scores):
        if len(chosen) >= limit:
            break
        chosen |= set(range(max(0, line - 2), min(n, line + 3)))
    return sorted(int(i) for i in chosen)
