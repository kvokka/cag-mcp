"""Resolve a quoted excerpt to a line range of the current file (whitespace-normalized match)."""

from __future__ import annotations

from collections.abc import Callable

from cag_mcp.corpus import unattr


def locate(text: str, quote: str) -> tuple[int, int] | None:
    needle = " ".join(quote.split())
    if not needle:
        return None
    chars: list[str] = []
    lines: list[int] = []  # the line of each normalized character
    line, in_space = 1, True
    for ch in text:
        if ch.isspace():
            if not in_space:
                chars.append(" ")
                lines.append(line)
            in_space = True
        else:
            chars.append(ch)
            lines.append(line)
            in_space = False
        if ch == "\n":
            line += 1
    i = "".join(chars).find(needle)
    if i < 0:
        return None
    return lines[i], lines[i + len(needle) - 1]


def resolve(citations: list[dict[str, str]], files: Callable[[str], str | None]) -> list[dict[str, object]]:
    """Every citation comes back: with `start`/`end` when found, otherwise `verified: False` and a reason.

    `files(path)` gives the current text of a corpus file, or None when it is not in the corpus or not readable.
    A cited path is taken in its prompt form (see `corpus.attr`) and comes back as the path of the file.
    """
    out: list[dict[str, object]] = []
    for c in citations:
        path, quote = unattr(c["path"]).removeprefix("./"), c["quote"]
        text = files(path)
        if text is None:
            out.append({"path": path, "quote": quote, "verified": False, "reason": "file not readable in the corpus"})
            continue
        found = locate(text, quote)
        if found is None:
            out.append({"path": path, "quote": quote, "verified": False, "reason": "quote not found in the file"})
        else:
            out.append({"path": path, "quote": quote, "verified": True, "start": found[0], "end": found[1]})
    return out


def format_citation(c: dict[str, object]) -> str:
    if c["verified"]:
        return f"{c['path']}:{c['start']}-{c['end']}"
    return f'{c["path"]} (unverified: {c["reason"]}) quote: "{c["quote"]}"'
