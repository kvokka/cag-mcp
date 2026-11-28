from pathlib import Path

from cag_mcp.corpus import matches, render_prefix, select
from cag_mcp.engine import Engine
from cag_mcp.store import build, snapshot_id

from .conftest import DOCS, PROJECT_TOML, init_repo, write

INC = ("docs/**/*.md", "*.md")


def test_git_selects_tracked_files_only(tmp_path: Path):
    repo = init_repo(
        tmp_path / "r", {".gitignore": "ignored.md\n", "a.md": "a\n", "docs/x/b.md": "b\n", "c.txt": "c\n"}
    )
    write(repo, {"untracked.md": "u\n", "ignored.md": "i\n"})
    sel = select(repo, INC, (), respect_gitignore=True)
    assert list(sel.files) == ["a.md", "docs/x/b.md"]


def test_git_reads_working_copy_and_skips_deleted_tracked(tmp_path: Path):
    repo = init_repo(tmp_path / "r", {"a.md": "old\n", "b.md": "b\n"})
    write(repo, {"a.md": "new\n"})
    (repo / "b.md").unlink()
    assert select(repo, INC, (), True).files == {"a.md": "new\n"}


def test_gitignore_off_selects_files_on_disk(tmp_path: Path):
    repo = init_repo(tmp_path / "r", {".gitignore": "ignored.md\n", "a.md": "a\n"})
    write(repo, {"untracked.md": "u\n", "ignored.md": "i\n"})
    sel = select(repo, INC, (), respect_gitignore=False)
    assert list(sel.files) == ["a.md", "ignored.md", "untracked.md"]


def test_outside_git_selects_files_on_disk(tmp_path: Path):
    write(tmp_path, {"a.md": "a\n", "docs/b.md": "b\n", "docs/deep/c.md": "c\n", "x.txt": "x\n"})
    sel = select(tmp_path, INC, (), respect_gitignore=True)
    assert list(sel.files) == ["a.md", "docs/b.md", "docs/deep/c.md"]


def test_exclude_wins_over_include(tmp_path: Path):
    write(tmp_path, {"docs/a.md": "a\n", "docs/gen/b.md": "b\n", "docs/gen/deep/c.md": "c\n"})
    sel = select(tmp_path, ("docs/**",), ("docs/gen/**",), True)
    assert list(sel.files) == ["docs/a.md"]


def test_files_behind_a_symlinked_parent_are_not_selected(tmp_path: Path):
    outside = tmp_path / "outside"
    write(outside, {"secret.md": "s\n"})
    repo = init_repo(tmp_path / "r", {"a.md": "a\n", "docs/b.md": "b\n"})
    (repo / "docs/b.md").unlink()
    (repo / "docs").rmdir()
    (repo / "docs").symlink_to(outside)  # git still tracks docs/b.md; the directory now leads outside
    write(outside, {"b.md": "outside\n"})
    (repo / "link.md").symlink_to(outside / "secret.md")
    for gitignore in (True, False):
        assert select(repo, ("**/*.md",), (), gitignore).files == {"a.md": "a\n"}


def test_non_utf8_files_are_skipped_and_listed(tmp_path: Path):
    write(tmp_path, {"a.md": "a\n", "bad.md": b"\xff\xfe\x00bad"})
    sel = select(tmp_path, ("*.md",), (), True)
    assert list(sel.files) == ["a.md"] and sel.skipped == ["bad.md"]


def test_glob_semantics():
    assert matches("README.md", ("*.md",))
    assert not matches("docs/a.md", ("*.md",))
    assert matches("docs/a.md", ("**/*.md",)) and matches("a.md", ("**/*.md",))
    assert matches("docs/x/y/a.md", ("docs/**",))
    assert matches("docs/a1.md", ("docs/a?.md",)) and not matches("docs/a12.md", ("docs/a?.md",))
    assert matches("docs/a.md", ("docs/[ab].md",)) and not matches("docs/c.md", ("docs/[!c]*.md",))


def test_prefix_is_byte_identical_across_runs_and_checkout_locations(tmp_path: Path, env, fake, clock):
    files = {"b.md": "bee\n", "a.md": "ay\n"}
    first, _ = render_prefix(files)
    assert render_prefix(dict(reversed(files.items())))[0] == first
    assert first.index(b'path="a.md"') < first.index(b'path="b.md"')
    assert str(tmp_path).encode() not in first

    # Two clones in different directories give the same prefix bytes and the same snapshot id.
    one = init_repo(tmp_path / "one", DOCS | {".cag-mcp.toml": PROJECT_TOML})
    two = init_repo(tmp_path / "elsewhere" / "two", DOCS | {".cag-mcp.toml": PROJECT_TOML})
    p1 = select(one, ("docs/**/*.md", "README.md"), (), True)
    p2 = select(two, ("docs/**/*.md", "README.md"), (), True)
    assert render_prefix(p1.files)[0] == render_prefix(p2.files)[0]
    s1 = build(tmp_path / "s1", p1.files, "m", "12h", 1.0)
    s2 = build(tmp_path / "s2", p2.files, "m", "12h", 999.0)
    assert s1.id == s2.id == snapshot_id(s1.prefix(), "m")
    assert snapshot_id(s1.prefix(), "other-model") != s1.id

    # What is sent is the stored file, byte for byte, on every question.
    eng = Engine(one, env=env, client_factory=lambda s: fake, clock=clock)
    eng.ask("How do I install?")
    clock.advance(60)
    eng.ask("Who approves a hotfix?")
    stored = next((Path(env["XDG_CACHE_HOME"]) / "cag-mcp").glob("*/default/*/prefix.txt")).read_bytes()
    assert [c["input"][0]["content"][0]["text"].encode() for c in fake.calls] == [stored, stored]
