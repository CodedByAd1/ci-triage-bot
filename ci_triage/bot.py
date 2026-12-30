"""Triage a failed GitHub Actions run (or a local log file) and report the lines that explain it."""
import argparse
import os
import re
import sys
from pathlib import Path

from . import gemini, model
from .github import GitHub
from .metrics import around_top, view
from .text import split_lines

MAX_JOBS = 5
MAX_COMMENT = 60_000  # GitHub rejects comments over 65,536 characters


def plain(text: str) -> str:
    """Show model-written text literally: no markdown, HTML, links or @mentions."""
    text = " ".join(text.split())[:600]
    text = re.sub(r"([\\`*_{}\[\]()>#+!|~])", r"\\\1", text).replace("&", "&amp;").replace("<", "&lt;")
    return text.replace("@", "@\u200b").replace("://", ":\u200b//").replace("www.", "www\u200b.")


def code_block(lines: list[str], shown) -> str:
    width = len(str(shown[-1] + 1))
    body = "\n".join(f"{i + 1:>{width}} | {lines[i][:300]}" for i in shown)
    # A fence must be longer than any run of backticks inside it.
    fence = "`" * max([3, *(len(run) + 1 for run in re.findall(r"`+", body))])
    return f"{fence}text\n{body}\n{fence}"


def triage(name: str, log: str) -> str:
    lines = split_lines(log)
    if not any(lines):
        return f"### {plain(name)}\n\nThe log is empty."
    scores = model.scores(lines)
    shown = around_top(scores)
    parts = [f"### {plain(name)}"]
    if os.environ.get("GEMINI_API_KEY"):
        try:
            answer, _ = gemini.diagnose(lines, model.excerpt(scores))
            label = "Likely cause" if answer["cause_visible"] else "Cause not visible in the log"
            parts.append(f"**{label}:** {plain(answer['cause'])}\n\n**Try first:** {plain(answer['suggestion'])}")
            shown = view(answer["first_line"], len(lines))
        except Exception as error:  # the trained model's lines are still useful on their own
            print(f"Gemini unavailable: {type(error).__name__}", file=sys.stderr)
    parts.append(f"Lines {shown[0] + 1}-{shown[-1] + 1} of {len(lines)}:\n\n{code_block(lines, shown)}")
    return "\n\n".join(parts)


def report(sections: list[str], skipped: int = 0) -> str:
    text, left_out = "## CI failure triage", skipped
    for section in sections:
        if len(text) + len(section) < MAX_COMMENT:
            text += "\n\n" + section
        else:
            left_out += 1
    if left_out:
        text += f"\n\n{left_out} more failed job(s) not shown."
    return text + "\n\n<sub>Automated triage; the lines and any explanation can be wrong.</sub>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, help="triage a local log file instead of a GitHub run")
    args = parser.parse_args()
    if args.log:
        print(triage(args.log.name, args.log.read_text("utf-8", "replace")))
        return
    github, run_id = GitHub(os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"]), int(os.environ["RUN_ID"])
    jobs = github.failed_jobs(run_id)
    if not jobs:
        print("No failed jobs in this run.")
        return
    body = report([triage(job["name"], github.job_log(job["id"])) for job in jobs[:MAX_JOBS]], len(jobs[MAX_JOBS:]))
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as file:
            file.write(body + "\n")
    pull = github.pull_request(run_id)
    if pull:
        github.upsert_comment(pull, body)
    print(f"Triaged {len(jobs)} failed job(s)" + (f" on PR {pull}" if pull else "; no open PR, wrote the job summary only"))


if __name__ == "__main__":
    main()
