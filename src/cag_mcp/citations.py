"""Resolve a quoted excerpt to a line range of the current file (whitespace-normalized match)."""

from __future__ import annotations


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


def resolve(citations: list[dict[str, str]], files: dict[str, str]) -> list[dict[str, object]]:
    """Every citation comes back: with `start`/`end` when found, otherwise `verified: False` and a reason."""
    out: list[dict[str, object]] = []
    for c in citations:
        path, quote = c["path"].removeprefix("./"), c["quote"]
        if path not in files:
            out.append({"path": path, "quote": quote, "verified": False, "reason": "file not in the corpus"})
            continue
        found = locate(files[path], quote)
        if found is None:
            out.append({"path": path, "quote": quote, "verified": False, "reason": "quote not found in the file"})
        else:
            out.append({"path": path, "quote": quote, "verified": True, "start": found[0], "end": found[1]})
    return out


def format_citation(c: dict[str, object]) -> str:
    if c["verified"]:
        return f"{c['path']}:{c['start']}-{c['end']}"
    return f'{c["path"]} (unverified: {c["reason"]}) quote: "{c["quote"]}"'
