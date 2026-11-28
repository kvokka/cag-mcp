from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from cag_mcp.engine import Engine
from cag_mcp.fake import FakeClient


def git(cwd: Path, *args: str) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def write(root: Path, files: dict[str, str | bytes]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content)


def commit(root: Path, message: str) -> None:
    # No user hooks or signing: the machine's git config must not change what a test sees.
    git(root, "add", "-A")
    git(
        root,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        message,
    )


def init_repo(root: Path, files: dict[str, str | bytes]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    write(root, files)
    git(root, "init", "-q", "-b", "main")
    commit(root, "init")
    return root


class Clock:
    def __init__(self, now: float = 1_800_000_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# A doc big enough (> 1,024 estimated tokens) for the fake cache to store it.
FILLER = "".join(f"Filler line {i} keeps the corpus above the minimum cacheable size.\n" for i in range(80))
DOCS = {
    "docs/install.md": "# Install\n\nRun `make install` to install the tool.\nThe installer needs Python 3.12.\n",
    "docs/release.md": "# Release\n\nA hotfix is approved by the release manager.\nTags follow semver.\n",
    "docs/filler.md": FILLER,
    "README.md": "# Demo\n\nSee docs/.\n",
}
PROJECT_TOML = '[corpus.default]\ninclude = ["docs/**/*.md", "README.md"]\n'


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    """An isolated environment: user config and state under tmp_path, no keys."""
    return {
        "HOME": str(tmp_path / "home"),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg-config"),
        "XDG_CACHE_HOME": str(tmp_path / "xdg-cache"),
    }


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return init_repo(tmp_path / "proj", DOCS | {".cag-mcp.toml": PROJECT_TOML})


@pytest.fixture
def fake(clock: Clock) -> FakeClient:
    return FakeClient(clock=clock)


@pytest.fixture
def engine(project: Path, env: dict[str, str], fake: FakeClient, clock: Clock) -> Engine:
    return Engine(project, env=env, client_factory=lambda s: fake, clock=clock)
