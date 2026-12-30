"""Logistic regression over hashed words of a line and its neighbours."""
import re
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression

from .baselines import KEYWORDS

HEX = re.compile(r"\b(?:0x)?[0-9a-f]{7,}\b", re.I)
WORDS = HashingVectorizer(n_features=2**18, ngram_range=(1, 2), token_pattern=r"[A-Za-z_]+|0+|[^\w\s]", norm="l2", alternate_sign=False)
NEAR = HashingVectorizer(n_features=2**16, token_pattern=r"[A-Za-z_]+|[^\w\s]", norm="l2", alternate_sign=False)


def normalise(line: str) -> str:
    return re.sub(r"\d+", "0", HEX.sub("HEX", line[:400]))


def features(lines: list[str]) -> csr_matrix:
    text = [normalise(line) for line in lines]
    n, seen = len(text), Counter(text)
    keyword = np.array([bool(KEYWORDS.search(line)) for line in lines], dtype=float)
    around = np.convolve(keyword, np.ones(11) / 11, "same")[:n] if n >= 11 else np.full(n, keyword.mean())
    from_end = np.arange(n, 0, -1)
    dense = np.column_stack([
        keyword,
        around,
        from_end / n,
        np.log1p(from_end) / 10,
        np.array([np.log1p(seen[t]) for t in text]) / 5,
        np.array([len(line) == 0 for line in lines]),
        np.array([line[:1].isspace() for line in lines]),
        np.array([line.startswith("$ ") for line in lines]),
    ])
    before = [" ".join(text[max(0, i - 3):i]) for i in range(n)]
    after = [" ".join(text[i + 1:i + 4]) for i in range(n)]
    return hstack([WORDS.transform(text), NEAR.transform(before), NEAR.transform(after), csr_matrix(dense)], format="csr", dtype=np.float32)


def sample(gold: set[int], n: int, rng, negatives: int = 150) -> tuple[np.ndarray, np.ndarray]:
    """Up to 30 labelled lines plus random others, so one huge log cannot dominate training."""
    yes = np.array(sorted(gold))
    no = np.setdiff1d(np.arange(n), yes)
    yes = rng.choice(yes, min(30, len(yes)), replace=False)
    no = rng.choice(no, min(negatives, len(no)), replace=False)
    return np.concatenate([yes, no]), np.concatenate([np.ones(len(yes)), np.zeros(len(no))])


def _fit(X, picks) -> LogisticRegression:
    rows = vstack([x[chosen] for x, (chosen, _) in zip(X, picks)])
    y = np.concatenate([labels for _, labels in picks])
    # Each log counts equally, however many of its lines were picked.
    weight = np.concatenate([np.full(len(labels), 100 / len(labels)) for _, labels in picks])
    return LogisticRegression(alpha=1 / 3, max_iter=300).fit(rows, y, sample_weight=weight)


def train(X: list[csr_matrix], gold: list[set[int]], rounds: int = 2):
    """Fit on random negatives, then add the lines the model wrongly ranks highest and refit.

    Also returns the (lines, labels) picked per log, which the re-ranker trains on.
    """
    rng = np.random.default_rng(0)
    picks = [sample(g, x.shape[0], rng) for x, g in zip(X, gold)]
    model = _fit(X, picks)
    for _ in range(rounds):
        for i, (x, g) in enumerate(zip(X, gold)):
            chosen, labels = picks[i]
            score = model.decision_function(x)
            score[list(g)] = -np.inf
            hard = np.setdiff1d(np.argsort(-score)[: min(50, x.shape[0] - len(g))], chosen)
            picks[i] = np.concatenate([chosen, hard]), np.concatenate([labels, np.zeros(len(hard))])
        model = _fit(X, picks)
    return model, picks
