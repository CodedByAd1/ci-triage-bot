import io
import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ci_triage import bot, gemini
from ci_triage.github import MARKER, GitHub

LOG = "setup\n" * 30 + "FAIL test_tax\nassert 100 == 108\n```\n@everyone [x](http://evil.example)\nexit 1"


@pytest.fixture
def fake_github():
    """A tiny GitHub that stores comments and redirects logs, as the real one does."""
    state = {"comments": [], "log_auth": "not requested", "pulls": [{"number": 7}]}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, code=200, **headers):
            self.send_response(code)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

        def body(self):
            return json.loads(self.rfile.read(int(self.headers["Content-Length"])))["body"]

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/repos/o/r/actions/runs/1/jobs":
                self.reply({"jobs": [{"id": 5, "name": "unit", "conclusion": "failure"}, {"id": 6, "name": "lint", "conclusion": "success"}]})
            elif path == "/repos/o/r/actions/jobs/5/logs":
                self.reply(b"", 302, Location="/blob")
            elif path == "/blob":
                state["log_auth"] = self.headers.get("Authorization")
                self.reply(LOG.encode())
            elif path == "/repos/o/r/actions/runs/1":
                self.reply({"pull_requests": state["pulls"], "head_sha": "abc"})
            elif path == "/repos/o/r/commits/abc/pulls":
                self.reply([{"number": 8, "state": "closed"}, {"number": 9, "state": "open"}])
            elif path == "/repos/o/r/issues/7/comments":
                self.reply(state["comments"])
            else:
                self.reply({}, 404)

        def do_POST(self):
            state["comments"].append({"id": 1, "body": self.body(), "user": {"type": "Bot"}})
            self.reply({}, 201)

        def do_PATCH(self):
            state["comments"][0]["body"] = self.body()
            self.reply({})

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield GitHub("o/r", "secret", f"http://127.0.0.1:{server.server_port}"), state
    server.shutdown()


def test_reads_failed_job_and_keeps_token_from_blob_storage(fake_github):
    github, state = fake_github
    jobs = github.failed_jobs(1)
    assert [job["name"] for job in jobs] == ["unit"]
    assert github.job_log(jobs[0]["id"]) == LOG
    assert state["log_auth"] is None


def test_finds_open_pull_request_for_forks(fake_github):
    github, state = fake_github
    assert github.pull_request(1) == 7
    state["pulls"] = []
    assert github.pull_request(1) == 9


def test_rerun_edits_the_same_comment(fake_github):
    github, state = fake_github
    github.upsert_comment(7, "first")
    github.upsert_comment(7, "second")
    assert [c["body"] for c in state["comments"]] == [f"{MARKER}\nsecond"]


def test_untrusted_text_stays_inert(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(gemini, "diagnose", lambda *_: ({"first_line": 30, "cause": "@admin <img src=x> [a](https://evil.example)", "suggestion": "ok", "cause_visible": True}, {}))
    text = bot.triage("unit", LOG)
    assert "````text\n" in text  # longer than the ``` inside the log
    assert "@admin" not in text and "<img" not in text and "https://" not in text
    assert "FAIL test_tax" in text


def test_still_reports_lines_when_gemini_fails(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(gemini, "diagnose", lambda *_: 1 / 0)
    assert "FAIL test_tax" in bot.triage("unit", LOG)
    assert "empty" in bot.triage("unit", "\n\n")


def test_report_stays_under_github_limit():
    text = bot.report(["x" * 40_000] * 3, skipped=2)
    assert len(text) < 65_536 and "4 more failed job(s)" in text


def test_waits_as_long_as_google_asks():
    def error(body):
        return urllib.error.HTTPError("", 429, "", {}, io.BytesIO(body))

    assert gemini._requested_delay(error(b'{"error": {"details": [{"retryDelay": "21.5s"}]}}')) == 22.5
    assert gemini._requested_delay(error(b"<html>")) == 0
    assert gemini._requested_delay(TimeoutError()) == 0


def test_gemini_line_numbers_are_clamped(monkeypatch):
    monkeypatch.setattr(gemini, "_ask", lambda text: ({"first_line": 99, "last_line": -4}, {}))
    answer, _ = gemini.diagnose(["a", "b", "c"], range(3))
    assert (answer["first_line"], answer["last_line"]) == (2, 2)
