"""Generated report headers for the research and benchmark harnesses: never typed by hand."""

from __future__ import annotations

import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _cmd(*args: str, cwd: Path | None = None) -> str:
    try:
        out = subprocess.run(args, capture_output=True, text=True, cwd=cwd, timeout=30, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return "not found"
    return (out.stdout.strip() or "not found") if out.returncode == 0 else "not found"


def _pkg(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def versions() -> dict[str, str]:
    repo = Path(__file__).resolve().parents[2]
    return {
        "cag-mcp commit": _cmd("git", "rev-parse", "--short", "HEAD", cwd=repo),
        "openai": _pkg("openai"),
        "mcp": _pkg("mcp"),
        "Python": platform.python_version(),
        "uv": _cmd("uv", "--version"),
        "Claude Code": _cmd("claude", "--version"),
    }


def header(title: str, extra: dict[str, str] | None = None, when: str | None = None) -> str:
    rows = {"Run (UTC)": when or utc_now()} | (extra or {}) | versions()
    return f"# {title}\n\n| | |\n|---|---|\n" + "".join(f"| {k} | {v} |\n" for k, v in rows.items()) + "\n"
