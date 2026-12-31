"""Compare Gemini with the trained model at finding the failure, on a fixed random sample of logs."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np

from ci_triage import gemini
from ci_triage.data import load
from ci_triage.metrics import around_top, evaluate
from ci_triage.model import excerpt
from evaluate import is_test, summarise

TAILS = {"gemini_tail": 500, "gemini_tail_200": 200}  # last lines sent; 200 matches the size of the bot's excerpt
CACHE = Path("data/cache/gemini_final.jsonl")


def as_scores(block: range, n: int) -> np.ndarray:
    out = np.zeros(n)
    out[list(block)] = np.linspace(2, 1, len(block))  # its first line counts as its best guess
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--logs", type=int, default=100)
    args = parser.parse_args()
    ours = joblib.load(f"data/cache/{'test' if args.final else 'dev'}_scores.joblib")["linear"]
    examples = [e for e in load()[0] if is_test(e.repo) == args.final]
    sample = [examples[i] for i in np.random.default_rng(0).permutation(len(examples))[: args.logs]]
    done = {}
    if CACHE.exists():
        done = {(r["model"], r["way"], r["id"]): r for r in map(json.loads, CACHE.read_text("utf-8").splitlines())}

    def ask(job):
        example, way = job
        key = (gemini.MODEL, way, example.id)
        if key not in done:
            n = len(example.lines)
            seen = range(max(0, n - TAILS[way]), n) if way in TAILS else excerpt(ours[example.id])
            time.sleep(5)  # stay under the free per-minute token quota
            answer, usage = gemini.diagnose(example.lines, seen)
            done[key] = dict(model=gemini.MODEL, way=way, id=example.id, first=answer["first_line"], stop=answer["last_line"] + 1, cause=answer["cause"], visible=answer["cause_visible"], tokens=usage["promptTokenCount"])
            with CACHE.open("a", encoding="utf-8") as file:
                file.write(json.dumps(done[key]) + "\n")
        return done[key]

    results, repos = {"model": gemini.MODEL, "logs": len(sample)}, [e.repo for e in sample]
    rows = [evaluate(ours[e.id], around_top(ours[e.id]), e.gold) for e in sample]
    results["trained"] = summarise(rows, repos)
    for way in (*TAILS, "gemini_hybrid"):
        with ThreadPoolExecutor(1) as pool:
            answers = list(pool.map(ask, [(e, way) for e in sample]))
        guesses = [as_scores(range(a["first"], a["stop"]), len(e.lines)) for a, e in zip(answers, sample)]
        results[way] = summarise([evaluate(g, around_top(g), e.gold) for g, e in zip(guesses, sample)], repos)
        results[way]["mean_input_tokens"] = round(np.mean([a["tokens"] for a in answers]))
    for name in ("trained", *TAILS, "gemini_hybrid"):
        print(name, results[name])
    if args.final:
        Path("results/gemini.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
