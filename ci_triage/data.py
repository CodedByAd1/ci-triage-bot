"""Load LogChunks (Brandt et al., MSR 2020, CC-BY-4.0) as lines plus labelled line numbers."""
import hashlib
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .text import split_lines

ZIP = Path(__file__).parent.parent / "data/raw/LogChunks.zip"
MD5 = "aafa45079bdae44e340f4474ca5c4340"
# LogChunks' XML also lost every "<" and "&", which broke 131 of 797 labels before they were ignored here.
IGNORED = re.compile(r"[\s\x00-\x1f\x7f-\x9f\ufffd<&]+")
ANSI_TAIL = re.compile(r"\x1b?\[[0-9;]*[A-Za-z]")  # XML cannot hold the escape byte, so labels may lack it


@dataclass
class Example:
    id: str
    repo: str
    lines: list[str]
    gold: set[int]


def squash(text: str) -> str:
    return IGNORED.sub("", ANSI_TAIL.sub("", text))


def align(log: str, chunk: str) -> set[int]:
    """Lines of `log` covered by the first occurrence of `chunk`, compared on visible text only."""
    raw = [squash(line) for line in log.split("\n")]
    target = squash(chunk)
    start = "".join(raw).find(target)
    if not target or start < 0:
        return set()
    gold, position = set(), 0
    for i, line in enumerate(raw):
        if line and position < start + len(target) and position + len(line) > start:
            gold.add(i)
        position += len(line)
    return gold


def load(path: Path = ZIP) -> tuple[list[Example], list[str]]:
    """Return the usable examples and the ids of logs whose label could not be located."""
    if hashlib.md5(path.read_bytes()).hexdigest() != MD5:
        raise ValueError(f"{path} is not the published LogChunks.zip")
    examples, unmatched = [], []
    with zipfile.ZipFile(path) as archive:
        labels = sorted(n for n in archive.namelist() if n.endswith(".xml") and "__MACOSX" not in n)
        for name in labels:
            for node in ET.fromstring(archive.read(name)).iter("Example"):
                log_id = node.findtext("Log").strip()
                log = archive.read(_member(archive, log_id)).decode("utf-8", "replace")
                gold = align(log, node.findtext("Chunk") or "")
                if gold:
                    examples.append(Example(log_id, log_id.split("/")[1], split_lines(log), gold))
                else:
                    unmatched.append(log_id)
    return examples, unmatched


def _member(archive: zipfile.ZipFile, log_id: str) -> str:
    return next(n for n in (f"LogChunks/logs/{log_id}", f"LogChunks/{log_id}") if n in archive.NameToInfo)
