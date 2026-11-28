"""Snapshots on disk and their cache ledger.

Layout: <state_dir>/<repo-id>/<corpus>/<snapshot-id>/{prefix.txt, manifest.json, ledger.json, *.lock}
"""

from __future__ import annotations

import contextlib
import fcntl  # shortcut: POSIX file locks only, add a msvcrt branch if Windows support is ever needed
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from cag_mcp.config import git
from cag_mcp.corpus import INSTRUCTIONS, render_prefix
from cag_mcp.provider import TTL_SECONDS, Usage

DEFAULT_BYTES_PER_TOKEN = 4.0
UNUSED_SNAPSHOT_SECONDS = 7 * 24 * 3600
TOKEN_KINDS = ("uncached", "cached", "written", "written_30m", "written_12h", "output")


def repo_id(project_root: Path) -> str:
    """From the git common directory, so every worktree of a repository shares snapshots; else the project root."""
    common = git(project_root, "rev-parse", "--path-format=absolute", "--git-common-dir")
    source = str(Path(common).resolve()) if common else str(project_root.resolve())
    return hashlib.sha256(source.encode()).hexdigest()[:16]


def corpus_dir(state_dir: Path, project_root: Path, corpus: str) -> Path:
    return state_dir / repo_id(project_root) / corpus


@contextlib.contextmanager
def file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _write_json(path: Path, data: object) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    os.replace(tmp, path)


@dataclass
class Ledger:
    created: float
    ttl: str
    prefix_bytes: int
    last_write: float | None = None
    last_read: float | None = None
    last_used: float | None = None
    bytes_per_token: float | None = None  # measured from usage after the first request
    requests: int = 0
    tokens: dict[str, int] = field(default_factory=lambda: dict.fromkeys(TOKEN_KINDS, 0))
    last_request: dict[str, int] = field(default_factory=dict)
    mismatch_alive_not_read: int = 0
    mismatch_dead_but_read: int = 0
    pinned: bool = False  # set by `rebuild`: the next question from a matching checkout uses this snapshot

    def ratio(self) -> float:
        return self.bytes_per_token or DEFAULT_BYTES_PER_TOKEN

    def prefix_tokens(self) -> int:
        return round(self.prefix_bytes / self.ratio())

    def expires(self, extends_on_read: bool) -> float | None:
        if self.last_write is None:
            return None
        start = max(self.last_write, self.last_read or 0) if extends_on_read else self.last_write
        return start + TTL_SECONDS[self.ttl]

    def alive(self, now: float, extends_on_read: bool) -> bool:
        exp = self.expires(extends_on_read)
        return exp is not None and now < exp


class Snapshot:
    def __init__(self, path: Path):
        self.path = path
        self.id = path.name
        self.manifest = json.loads((path / "manifest.json").read_text())

    @property
    def model(self) -> str:
        return self.manifest["model"]

    @property
    def files(self) -> dict[str, dict]:
        return self.manifest["files"]

    def prefix(self) -> bytes:
        return (self.path / "prefix.txt").read_bytes()

    def contents(self, paths: list[str] | None = None) -> dict[str, str]:
        data = self.prefix()
        wanted = self.files if paths is None else paths
        return {p: data[slice(*self.files[p]["range"])].decode() for p in wanted}

    def ledger(self) -> Ledger:
        return Ledger(**json.loads((self.path / "ledger.json").read_text()))

    def update_ledger(self, change) -> Ledger:
        """Read-modify-write of the ledger under its own lock; `change` mutates the Ledger in place."""
        with file_lock(self.path / "ledger.lock"):
            ledger = self.ledger()
            change(ledger)
            _write_json(self.path / "ledger.json", asdict(ledger))
        return ledger

    def record(self, usage: Usage, predicted_alive: bool, ttl: str, sent_bytes: int, now: float) -> Ledger:
        """Update the ledger from the `usage` of one request."""

        def change(lg: Ledger) -> None:
            if lg.bytes_per_token is None and usage.input:
                lg.bytes_per_token = sent_bytes / usage.input
            if usage.written:
                lg.last_write, lg.ttl = now, ttl
            if usage.cached:
                lg.last_read = now
            if predicted_alive and not usage.cached:
                lg.mismatch_alive_not_read += 1
            if not predicted_alive and usage.cached:
                lg.mismatch_dead_but_read += 1
            lg.last_used = now
            lg.pinned = False
            lg.requests += 1
            current = {kind: getattr(usage, kind) for kind in TOKEN_KINDS}
            for key, value in current.items():
                lg.tokens[key] = lg.tokens.get(key, 0) + value
            lg.last_request = current

        return self.update_ledger(change)


def snapshot_id(prefix: bytes, model: str) -> str:
    h = hashlib.sha256()
    for part in (prefix, model.encode(), INSTRUCTIONS.encode()):
        h.update(hashlib.sha256(part).digest())
    return h.hexdigest()[:20]


def build(cdir: Path, files: dict[str, str], model: str, ttl: str, now: float) -> Snapshot:
    """Render and store a snapshot; identical content, model and instructions give the same snapshot."""
    prefix, ranges = render_prefix(files)
    sid = snapshot_id(prefix, model)
    target = cdir / sid
    if (target / "ledger.json").is_file():
        return Snapshot(target)
    cdir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".build-", dir=cdir))
    manifest = {
        "model": model,
        "files": {p: {"sha256": hashlib.sha256(files[p].encode()).hexdigest(), "range": ranges[p]} for p in ranges},
    }
    (tmp / "prefix.txt").write_bytes(prefix)
    _write_json(tmp / "manifest.json", manifest)
    _write_json(tmp / "ledger.json", asdict(Ledger(created=now, ttl=ttl, prefix_bytes=len(prefix), last_used=now)))
    try:
        os.rename(tmp, target)
    except OSError:  # another process stored the same snapshot first
        shutil.rmtree(tmp, ignore_errors=True)
    return Snapshot(target)


def snapshots(cdir: Path) -> list[Snapshot]:
    if not cdir.is_dir():
        return []
    out = []
    for p in sorted(cdir.iterdir()):
        if p.is_dir() and not p.name.startswith(".") and (p / "ledger.json").is_file():
            out.append(Snapshot(p))
    return out


def cleanup(cdir: Path, now: float, keep: str | None = None) -> None:
    """Remove snapshot directories unused for 7 days (and stale half-built ones)."""
    if not cdir.is_dir():
        return
    for p in cdir.iterdir():
        if p.name.startswith(".build-") and time.time() - p.stat().st_mtime > 3600:  # mtime is wall-clock time
            shutil.rmtree(p, ignore_errors=True)
    for snap in snapshots(cdir):
        lg = snap.ledger()
        if snap.id != keep and now - (lg.last_used or lg.created) > UNUSED_SNAPSHOT_SECONDS:
            shutil.rmtree(snap.path, ignore_errors=True)


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
