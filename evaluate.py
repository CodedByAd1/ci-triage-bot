"""Score every method on LogChunks. Trained models only ever score repos they were not trained on."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
from joblib import Memory, Parallel, delayed
from sklearn.model_selection import GroupKFold

from ci_triage import baselines, linear, model
from ci_triage.data import load
from ci_triage.metrics import around_top, evaluate, window


def is_test(repo: str) -> bool:
    """About 30% of repos, picked by hash before any tuning, are only scored with --final."""
    return int(hashlib.sha256(repo.encode()).hexdigest(), 16) % 10 < 3


def folds(examples, final: bool):
    repos = [e.repo for e in examples]
    if final:
        test = np.array([is_test(r) for r in repos])
        return [(np.flatnonzero(~test), np.flatnonzero(test))]
    return list(GroupKFold(5).split(examples, groups=repos))


def all_features(logs: list[list[str]]) -> list:
    return Parallel(n_jobs=6)(delayed(linear.features)(lines) for lines in logs)


def linear_scores(examples, splits) -> tuple[list, list]:
    """Held-out scores per log, and per fold the training lines each model used."""
    X = Memory("data/cache", verbose=0).cache(all_features)([e.lines for e in examples])
    found = Parallel(n_jobs=5)(delayed(_fold)(
        [X[i] for i in train], [examples[i].gold for i in train], [X[i] for i in test]) for train, test in splits)
    scores = [None] * len(examples)
    for (_, test), (part, _, _) in zip(splits, found):
        for i, score in zip(test, part):
            scores[i] = score
    return scores, [(model, picks) for _, model, picks in found]


def _fold(X, gold, X_test):
    fitted, picks = linear.train(X, gold)
    return [fitted.predict_proba(x)[:, 1] for x in X_test], fitted, picks


def reranked_scores(examples, splits, first, fitted) -> list:
    import reranker

    scores = [None] * len(examples)
    for (train, test), (_, picks) in zip(splits, fitted):
        began, rng, pairs, y = time.time(), np.random.default_rng(0), [], []
        for i, (chosen, labels) in zip(train, picks):
            # All labelled lines, plus 40 others: the last ones are the hard negatives.
            keep = np.concatenate([np.flatnonzero(labels), rng.permutation(np.flatnonzero(labels[:180] == 0))[:15], np.flatnonzero(labels == 0)[-25:]])
            keep = np.unique(keep)
            pairs += [reranker.pair(examples[i].lines, line) for line in chosen[keep]]
            y.append(labels[keep])
        trained = reranker.train(pairs, np.concatenate(y))
        for i in test:
            scores[i] = reranker.rerank(*trained, examples[i].lines, first[i])
        print(f"  re-ranker fold: {len(pairs)} lines, {time.time() - began:.0f}s", flush=True)
    return scores


def summarise(rows: list[dict], repos: list[str]) -> dict:
    """Mean over logs, with a 95% interval from resampling whole repos."""
    names = sorted(set(repos))
    member = np.array([names.index(r) for r in repos])
    draws = np.random.default_rng(0).multinomial(len(names), np.ones(len(names)) / len(names), size=2000)
    weight = draws[:, member]
    out = {}
    for key in rows[0]:
        value = np.array([row[key] for row in rows])
        boot = weight @ value / weight.sum(1)
        out[key] = [round(float(v), 3) for v in (value.mean(), *np.percentile(boot, [2.5, 97.5]))]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="score the locked test repos")
    parser.add_argument("--reranker", action="store_true", help="also train the MiniLM re-ranker (needs a GPU)")
    args = parser.parse_args()
    final = args.final
    examples, unmatched = load()
    if not final:
        examples = [e for e in examples if not is_test(e.repo)]
    splits = folds(examples, final)
    scored = sorted(i for _, test in splits for i in test)
    repos = [examples[i].repo for i in scored]
    print(f"{'FINAL TEST' if final else 'development'}: {len(scored)} logs, {len(set(repos))} repos; labels not located: {unmatched}")
    Path("data/cache").mkdir(exist_ok=True)
    methods = {name: [getattr(baselines, name)(e.lines) for e in examples] for name in ("tail", "grep_first", "grep_last")}
    methods["linear"], fitted = linear_scores(examples, splits)
    if final:
        model.save(fitted[0][0])  # ship exactly the model that was tested
    if args.reranker:
        methods["reranked"] = reranked_scores(examples, splits, methods["linear"], fitted)
    joblib.dump({m: {examples[i].id: methods[m][i] for i in scored} for m in methods if m in ("linear", "reranked")},
                f"data/cache/{'test' if final else 'dev'}_scores.joblib")
    results = {}
    for name, scores in methods.items():
        for view, show in (("window", window), ("around", around_top)):
            rows = [evaluate(scores[i], show(scores[i]), examples[i].gold) for i in scored]
            results[f"{name}/{view}"] = r = summarise(rows, repos)
            print(f"{name + '/' + view:20}", "  ".join(f"{k} {v[0]:.3f} [{v[1]:.2f}, {v[2]:.2f}]" for k, v in r.items()))
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{'test' if final else 'dev'}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
