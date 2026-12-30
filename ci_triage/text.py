"""Turn a raw CI log into clean lines."""
import re

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-_]")
TIMESTAMP = re.compile(r"^\ufeff?\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+Z ?")  # GitHub Actions prefix
TRAVIS = re.compile(r"travis_(?:fold|time):(?:start|end):\S*")


def clean(line: str) -> str:
    line = TIMESTAMP.sub("", ANSI.sub("", line))
    line = TRAVIS.sub("", line).rstrip("\r\n")
    # A progress bar redraws itself after each \r; only the last draw stays visible.
    return line.rsplit("\r", 1)[-1].rstrip()


def split_lines(log: str) -> list[str]:
    """Split on \\n only, so line numbers match the raw log."""
    return [clean(line) for line in log.split("\n")]
