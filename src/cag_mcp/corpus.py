"""Corpus selection and the rendering of the cached prefix."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

INSTRUCTIONS = """\
You answer questions about the documentation of a software project. The documentation follows: every file is \
wrapped in <file path="..."> ... </file>, sorted by path. After the snapshot there may be an <overlay> with later \
changes to those files; the overlay supersedes the snapshot wherever they disagree.

Rules:
- Answer briefly, in a few sentences, from the documentation only.
- Set `answered` to false when the documentation does not answer the question, and say so in `answer`.
- Cite every file your answer relies on. A citation is the file path exactly as given in the delimiter and a short \
quote copied verbatim from the current content of that file (one to three lines, no ellipsis, no paraphrase).
- Never invent paths, quotes or facts.
"""


@dataclass(frozen=True)
class Selection:
    files: dict[str, str]  # relative POSIX path -> text, sorted by path
    skipped: list[str]  # not valid UTF-8


@lru_cache(maxsize=256)
def _mask_regex(mask: str) -> re.Pattern[str]:
    """Glob to regex: `**` crosses directories, `*` and `?` do not, `[...]` is a character class."""
    out, i = "", 0
    while i < len(mask):
        c = mask[i]
        if mask.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif mask.startswith("**", i):
            out, i = out + ".*", i + 2
        elif c == "*":
            out, i = out + "[^/]*", i + 1
        elif c == "?":
            out, i = out + "[^/]", i + 1
        elif c == "[" and (end := mask.find("]", i + 2)) != -1:
            body = mask[i + 1 : end].replace("[", "\\[")  # `[[]` matches a literal `[`
            out += "[" + ("^" + body[1:] if body.startswith("!") else body) + "]"
            i = end + 1
        else:
            out, i = out + re.escape(c), i + 1
    return re.compile(out + r"\Z")


def matches(path: str, masks: tuple[str, ...] | list[str]) -> bool:
    return any(_mask_regex(m).match(path) for m in masks)


def _git_files(root: Path) -> list[str] | None:
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=False)
    except FileNotFoundError:
        return None
    if out.returncode != 0:
        return None
    return [p for p in out.stdout.decode("utf-8", "surrogateescape").split("\0") if p]


def _disk_files(root: Path) -> list[str]:
    paths = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        rel = Path(dirpath).relative_to(root)
        paths += [(rel / f).as_posix() for f in filenames if f != ".git"]  # a worktree's `.git` pointer file
    return paths


def select(root: Path, include: tuple[str, ...], exclude: tuple[str, ...], respect_gitignore: bool) -> Selection:
    """Tracked files inside git with respect_gitignore, otherwise files on disk; both by the same masks."""
    candidates = _git_files(root) if respect_gitignore else None
    if candidates is None:
        candidates = _disk_files(root)
    files, skipped = {}, []
    for rel in sorted(set(candidates)):
        if not matches(rel, include) or matches(rel, exclude):
            continue
        try:
            files[rel] = read_file(root, rel)
        except UnicodeDecodeError:
            skipped.append(rel)
        except OSError:
            continue  # tracked but deleted in this checkout, or a link that could point outside the project
    return Selection(files=files, skipped=skipped)


def read_file(root: Path, rel: str) -> str:
    """The text of a regular file of the project. OSError for a missing file or one reached through a symlink
    (the file or any parent directory), which could point outside the project; UnicodeDecodeError if not UTF-8."""
    path = root / rel
    if path.resolve() != root.resolve() / rel or not path.is_file():
        raise FileNotFoundError(f"{rel}: not a regular file inside the project")
    return path.read_bytes().decode("utf-8")


def attr(path: str) -> str:
    """A path as written in the prompt's `path="..."` attributes; `unattr` reverses it."""
    return path.replace("&", "&amp;").replace('"', "&quot;")


def unattr(path: str) -> str:
    """The path of a file from its prompt form, so `R&amp;D.md` is `R&D.md` and `R&amp;amp;D.md` is `R&amp;D.md`."""
    return re.sub(r"&(amp|quot);", lambda m: "&" if m[1] == "amp" else '"', path)


def file_block(path: str, text: str) -> str:
    return f'<file path="{attr(path)}">\n{text}\n</file>\n'


def render_prefix(files: dict[str, str]) -> tuple[bytes, dict[str, list[int]]]:
    """The cached prefix and, per file, the byte range of its content inside it.

    Holds nothing that changes between requests: no timestamps, no absolute paths.
    """
    head = (INSTRUCTIONS + "\n<snapshot>\n").encode()
    parts, offsets, pos = [head], {}, len(head)
    for path in sorted(files):
        opening = f'<file path="{attr(path)}">\n'.encode()
        body = files[path].encode()
        offsets[path] = [pos + len(opening), pos + len(opening) + len(body)]
        chunk = opening + body + b"\n</file>\n"
        parts.append(chunk)
        pos += len(chunk)
    parts.append(b"</snapshot>\n")
    return b"".join(parts), offsets
