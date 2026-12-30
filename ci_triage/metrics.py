"""Metrics for one log. `scores` ranks lines; `gold` is the set of labelled line indexes."""
import numpy as np

BUDGET = 20  # lines the bot may show


def ranking(scores) -> np.ndarray:
    """Best line first; on a tie the later line wins, as failures sit near the end."""
    scores = np.asarray(scores, dtype=float)
    return np.lexsort((-np.arange(len(scores)), -scores))


def window(scores, budget: int = BUDGET) -> range:
    """The contiguous block of `budget` lines with the highest total score."""
    scores = np.asarray(scores, dtype=float)
    if len(scores) <= budget:
        return range(len(scores))
    totals = np.convolve(scores, np.ones(budget), "valid")
    # Rounding hides float noise, so real ties go to the later window.
    start = len(totals) - 1 - int(np.argmax(np.round(totals[::-1], 9)))
    return range(start, start + budget)


def view(line: int, n: int) -> range:
    """20 lines around `line`: what a person sees after jumping to it."""
    start = min(max(0, line - 5), max(0, n - BUDGET))
    return range(start, min(start + BUDGET, n))


def around_top(scores) -> range:
    return view(int(ranking(scores)[0]), len(scores))


def evaluate(scores, shown, gold: set[int]) -> dict[str, float]:
    order = ranking(scores)
    first = next(i for i, line in enumerate(order, 1) if int(line) in gold)
    found = len(gold & set(shown))
    return {
        "top1": float(first == 1),
        "mrr": 1 / first,
        "hit": float(found > 0),
        # A 200-line chunk cannot fit in 20 lines, so recall is out of what could fit.
        "recall": found / min(len(gold), BUDGET),
    }
