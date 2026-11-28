"""The overlay: one cumulative difference between a snapshot and the files of the asking checkout."""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field

from cag_mcp.corpus import attr

HEADER = (
    "<overlay>\nThe documentation changed after the snapshot above. These changes supersede it: a <diff> is a "
    "unified diff of a file, a <file> is the whole current file, a <deleted/> file no longer exists.\n"
)


@dataclass
class Overlay:
    text: str = ""
    diffs: list[str] = field(default_factory=list)
    whole: list[str] = field(default_factory=list)  # changed files sent whole
    new: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.text

    @property
    def size(self) -> int:
        return len(self.text.encode())


def compute(old: dict[str, str], current: dict[str, str], whole_file_percent: int) -> Overlay:
    """`old` maps the snapshot's paths to their content; only paths whose content differs are diffed."""
    ov = Overlay()
    parts = []
    for path in sorted(old.keys() | current.keys()):
        if path not in current:
            ov.deleted.append(path)
            parts.append(f'<deleted path="{attr(path)}"/>\n')
        elif path not in old:
            ov.new.append(path)
            parts.append(f'<file path="{attr(path)}" status="new">\n{current[path]}\n</file>\n')
        elif old[path] != current[path]:
            diff = "".join(
                # an unterminated last line gets the marker of GNU diff instead of running into the next line
                line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                for line in difflib.unified_diff(
                    old[path].splitlines(keepends=True),
                    current[path].splitlines(keepends=True),
                    fromfile=f"a/{path}",
                    tofile=f"b/{path}",
                )
            )
            if len(diff.encode()) > len(current[path].encode()) * whole_file_percent / 100:
                ov.whole.append(path)
                parts.append(f'<file path="{attr(path)}" status="changed">\n{current[path]}\n</file>\n')
            else:
                ov.diffs.append(path)
                parts.append(f'<diff path="{attr(path)}">\n{diff}</diff>\n')
    if parts:
        ov.text = HEADER + "".join(parts) + "</overlay>\n"
    return ov
