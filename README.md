# CI failure triage bot

When a GitHub Actions run fails on a pull request, this bot comments the 20 log lines that explain why, with a likely cause and something to try first.

A small trained model scores every line of the log. If a Gemini key is set, Gemini reads about 200 lines (the last 100 plus the model's best picks), finds the failure and explains it. Without a key, or if Gemini fails, the bot shows the trained model's lines and sends nothing to Google.

## Example

From [a pull request in this repository](https://github.com/CodedByAd1/ci-triage-bot/pull/1) that breaks a test on purpose. The bot picked these lines out of 261:

> **Likely cause:** AssertionError in tests/test_core.py where test_view_stays_inside_the_log failed because view(99, 100) returned range(94, 100) instead of the expected range(80, 100).
>
> **Try first:** Check the view function implementation in the codebase to ensure it correctly bounds ranges near the end of the log.
>
> ```text
> 197 | ________________________ test_view_stays_inside_the_log ________________________
> 198 | 
> 199 |     def test_view_stays_inside_the_log():
> 200 |         assert view(0, 100) == range(20)
> 201 |         assert view(50, 100) == range(45, 65)
> 202 | >       assert view(99, 100) == range(80, 100)
> 203 | E       assert range(94, 100) == range(80, 100)
> ```

Shortened here: the comment shows 20 lines. This is one demo; accuracy is measured below.

## Results

Measured on [LogChunks](https://zenodo.org/records/3632351): 797 failed Travis CI logs from 80 repositories, where a person marked the lines that explain each failure. Test repositories were never used for training or tuning.

**Does a marked line appear in the 20 lines shown?** 100 random logs from the 30 test repositories:

| Method | Marked line shown | First guess is a marked line | Input tokens per log |
|---|---|---|---|
| Trained model alone | 61% (45–76) | 44% (30–57) | 0 |
| Gemini on the last 500 lines | 82% (70–92) | 65% (52–78) | 15,149 |
| Gemini on the last 200 lines | 74% (59–88) | 63% (48–78) | 6,757 |
| **Trained model + Gemini (this bot)** | **84% (72–95)** | **65% (51–79)** | **6,368** |

The bot beats the trained model alone by 23 points (7–39). It is level with giving Gemini the last 500 lines (+2, −8 to 12) and uses 58% fewer tokens.

Most of that saving comes from sending fewer lines: the last 200 alone save 55%, but lose 8 points (1–17). Letting the trained model pick about 200 lines instead shows the failure 10 points more often than the last 200 (3–20). First-guess accuracy is about the same for all three Gemini rows.

**Trained model against what people do by hand**, on all 298 test logs:

| Method | Marked line shown | First guess is a marked line |
|---|---|---|
| Last 20 lines | 41% (28–55) | 0% |
| Keyword search (best of 4 variants) | 42% (30–54) | 9% (3–17) |
| **Trained model** | **59% (46–71)** | **42% (30–54)** |

Brackets are 95% intervals from resampling whole repositories. The Gemini model is `gemini-3.5-flash-lite`.

### What did not work

A fine-tuned MiniLM re-ranker raised first-guess accuracy from 51% to 59% in cross-validation on the 50 development repositories. On the 30 test repositories it gave no gain: 42% with and without it. The bot leaves it out, which also removes PyTorch. The code is in `reranker.py`.

### Limits

- **Explanations are not scored.** The numbers cover finding the lines, not whether the written cause and suggestion are right.
- The logs are from Travis CI, up to 2019. Accuracy on GitHub Actions logs has not been measured.
- LogChunks is public, so Gemini may have seen it in training. The trained model has not seen the test repositories.
- Each log has one marked block, the first description of the failure. A correct line elsewhere counts as a miss.
- 7 of the 797 logs, all from one repository, are left out because their marked text could not be found in the log.
- One early run, before the test repositories were set aside, printed combined scores for all 80. No choice was based on it.

## Use it

Copy [`examples/triage.yml`](examples/triage.yml) to `.github/workflows/` in your repository and set the names of the workflows to watch. To get explanations, add a `GEMINI_API_KEY` secret. This sends log lines to Google, so check that is acceptable before using it on a private repository.

On a local log file:

```
uv run --no-dev python -m ci_triage.bot --log build.log
```

## How it works

1. `text.py` strips colours, timestamps and progress bars.
2. `linear.py` is a logistic regression over hashed words of each line and its neighbours, plus position, repetition and keyword features. It trains on random lines, then twice more on the lines it wrongly ranked highest.
3. `gemini.py` asks for the line numbers, cause and suggestion in one call.
4. `github.py` fetches the failed jobs' logs and creates or updates a single comment.

Logs are untrusted. Gemini is told to ignore instructions in them, its text is escaped so it cannot add links, HTML or mentions, and the workflow never checks out pull request code.

## Reproduce

Save `LogChunks.zip` (24 MB) from [Zenodo](https://zenodo.org/records/3632351) in `data/raw/`, then:

```
uv run pytest
uv run python evaluate.py                    # cross-validation on development repositories
uv run python evaluate.py --final            # train, score the test repositories, save weights
uv run python benchmark_gemini.py --final    # needs GEMINI_API_KEY; about 200 requests
```

Add `--group train` and `--reranker` to `evaluate.py` to include the re-ranker (NVIDIA GPU).

## Credit

LogChunks: C. E. Brandt, A. Panichella, A. Zaidman, M. Beller, "LogChunks: A Data Set for Build Log Analysis", MSR 2020, CC BY 4.0.
