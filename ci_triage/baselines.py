"""What a developer would try before any ML."""
import re

import numpy as np

KEYWORDS = re.compile(r"\b(error|fail(ed|ure|ures)?|fatal|exception|panic|traceback|undefined|cannot|not found)\b|ERR!", re.I)


def tail(lines: list[str]) -> np.ndarray:
    return np.arange(len(lines), dtype=float) / max(len(lines), 1)


def grep_first(lines: list[str]) -> np.ndarray:
    hits = np.array([bool(KEYWORDS.search(line)) for line in lines], dtype=float)
    return hits * (2 - tail(lines))


def grep_last(lines: list[str]) -> np.ndarray:
    hits = np.array([bool(KEYWORDS.search(line)) for line in lines], dtype=float)
    return hits * (1 + tail(lines))
