import numpy as np

from ci_triage.data import align
from ci_triage.metrics import evaluate, ranking, view, window
from ci_triage.model import excerpt, scores
from ci_triage.text import split_lines


def test_clean_strips_noise_but_keeps_line_numbers():
    log = "2024-01-02T03:04:05.1234567Z \x1b[31mError: boom\x1b[0m\r\n10%\r50%\r100%\n\ntravis_fold:end:x\r\x1b[0Kdone"
    assert split_lines(log) == ["Error: boom", "100%", "", "done"]


def test_ranking_breaks_ties_towards_the_end():
    assert ranking([1, 3, 3, 0]).tolist() == [2, 1, 0, 3]


def test_window_finds_dense_block_and_handles_short_logs():
    scores = np.zeros(100)
    scores[40:45] = 1
    assert set(range(40, 45)) <= set(window(scores))
    assert window([1, 2]) == range(2)
    assert window(np.zeros(30)) == range(10, 30)


def test_evaluate():
    scores = [0, 5, 4, 0]
    assert evaluate(scores, [1, 2], {2, 3}) == {"top1": 0, "mrr": 0.5, "hit": 1, "recall": 0.5}
    assert evaluate(np.arange(100), range(80, 100), set(range(50, 100)))["recall"] == 1


def test_align_survives_lost_characters_and_takes_first_occurrence():
    log = "ok\n\x1b[31mat <main> && x\x1b[0m\n\n  boom\nok\nat <main> && x\nboom"
    assert align(log, "at main>  x\nboom") == {1, 3}
    assert align(log, "missing") == set()


def test_view_stays_inside_the_log():
    assert view(0, 100) == range(20)
    assert view(50, 100) == range(45, 65)
    assert view(99, 100) == range(80, 100)
    assert view(2, 7) == range(7)


def test_excerpt_keeps_the_tail_and_the_best_lines():
    values = np.zeros(1000)
    values[300] = 1
    seen = excerpt(values)
    assert {298, 302, 999, 900} <= set(seen) and len(seen) <= 204
    assert excerpt([0.1, 0.2]) == [0, 1]


def test_shipped_model_finds_an_obvious_failure():
    log = [f"Compiling module {i}" for i in range(200)] + ["src/app.c:10:5: error: 'x' undeclared"] + ["Done."] * 5
    assert int(ranking(scores(log))[0]) == 200
