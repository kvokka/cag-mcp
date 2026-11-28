from pathlib import Path

import pytest

from cag_mcp import store
from cag_mcp.engine import Engine

from .conftest import DOCS, PROJECT_TOML, commit, git, write

H = 3600


def corpus_dir(engine: Engine) -> Path:
    s = engine._config().corpora["default"]
    return store.corpus_dir(s.state_dir, engine.project_root, "default")


def choose(engine: Engine):
    cfg = engine._config()
    return engine.choose(cfg.corpora["default"], engine._select(cfg, cfg.corpora["default"]))


def test_unchanged_checkout_reuses_the_live_snapshot(engine, fake):
    engine.ask("How do I install?")
    first = choose(engine)
    assert first.snapshot is not None and first.overlay.empty
    engine.ask("Who approves a hotfix?")
    assert len(store.snapshots(corpus_dir(engine))) == 1
    assert fake.calls[1]["input"][0] == fake.calls[0]["input"][0] and len(fake.calls[1]["input"]) == 2


def test_small_edit_uses_an_overlay_on_the_live_snapshot(engine, project, fake):
    write(project, {".cag-mcp.toml": "[overlay]\nmax_percent = 50\n" + PROJECT_TOML})
    engine.ask("How do I install?")
    filler = (project / "docs/filler.md").read_text()
    write(project, {"docs/filler.md": filler.replace("Filler line 40 keeps", "Filler line 40 now tells about zebras,")})
    choice = choose(engine)
    assert choice.snapshot is not None and choice.overlay.diffs == ["docs/filler.md"]
    reply = engine.ask("Which line tells about zebras?")
    assert len(store.snapshots(corpus_dir(engine))) == 1
    assert "+Filler line 40 now tells about zebras" in fake.calls[-1]["input"][1]["content"]
    assert "docs/filler.md:41-41" in reply  # resolved in the current file, not in the snapshot


def test_smallest_overlay_wins_among_live_snapshots(engine, project):
    base = (project / "docs/release.md").read_text()
    engine.ask("q one")
    snap_a = choose(engine).snapshot.id
    write(project, {"docs/big.md": "".join(f"New fact number {i} about the release.\n" for i in range(60))})
    commit(project, "add big")
    engine.rebuild()
    engine.ask("q two")  # writes the cache of snapshot B
    snap_b = choose(engine).snapshot.id
    assert snap_a != snap_b and len(store.snapshots(corpus_dir(engine))) == 2

    write(project, {"docs/release.md": base + "One more line.\n"})  # B plus a small edit
    choice = choose(engine)
    assert (choice.snapshot.id, choice.overlay.diffs + choice.overlay.whole) == (snap_b, ["docs/release.md"])

    (project / "docs/big.md").unlink()
    write(project, {"docs/release.md": base})  # back to exactly A (big.md is tracked but gone from disk)
    choice = choose(engine)
    assert choice.snapshot.id == snap_a and choice.overlay.empty


def test_dead_cache_gives_a_fresh_snapshot(engine, project, clock, fake):
    engine.ask("q")
    old = choose(engine).snapshot.id
    write(project, {"docs/install.md": "# Install\n\nUse pipx.\n"})
    clock.advance(12 * H + 1)
    choice = choose(engine)
    assert choice.snapshot is None and "no snapshot with a live cache" in choice.reason
    engine.ask("How do I install?")
    assert len(fake.calls[-1]["input"]) == 2  # no overlay on a fresh snapshot
    new = choose(engine).snapshot.id
    assert new != old and len(store.snapshots(corpus_dir(engine))) == 2


def test_overlay_over_max_percent_gives_a_new_snapshot(engine, project, fake):
    engine.ask("q")
    write(project, {"docs/new.md": "".join(f"Another long line of new documentation {i}.\n" for i in range(40))})
    commit(project, "add new.md")
    choice = choose(engine)
    assert choice.snapshot is None and "overlay.max_percent" in choice.reason
    engine.ask("q")
    assert len(fake.calls[-1]["input"]) == 2 and len(store.snapshots(corpus_dir(engine))) == 2


def test_overlay_over_max_tokens_gives_a_new_snapshot(engine, project):
    write(project, {".cag-mcp.toml": "[overlay]\nmax_percent = 0\nmax_tokens = 20\n" + PROJECT_TOML})
    engine.ask("q")
    write(project, {"docs/install.md": "# Install\n\nRun `make setup` to install the tool, then reboot twice.\n"})
    choice = choose(engine)
    assert choice.snapshot is None and "overlay.max_tokens" in choice.reason

    write(project, {".cag-mcp.toml": "[overlay]\nmax_percent = 0\nmax_tokens = 0\n" + PROJECT_TOML})
    assert choose(engine).snapshot is not None  # both limits disabled


def test_overlay_disabled_rebuilds_on_any_change(engine, project):
    write(project, {".cag-mcp.toml": "[overlay]\nenabled = false\n" + PROJECT_TOML})
    engine.ask("q")
    assert choose(engine).snapshot is not None
    write(project, {"docs/install.md": "changed\n"})
    choice = choose(engine)
    assert choice.snapshot is None and "disabled" in choice.reason


def test_worktrees_share_a_repo_id_and_snapshots(engine, project, env, fake, clock, tmp_path):
    wt = tmp_path / "wt"
    git(project, "worktree", "add", "-q", "-b", "feature", str(wt))
    assert store.repo_id(wt) == store.repo_id(project)
    engine.ask("How do I install?")
    other = Engine(wt, env=env, client_factory=lambda s: fake, clock=clock)
    other.ask("How do I install?")
    assert len(store.snapshots(corpus_dir(engine))) == 1
    assert store.snapshots(corpus_dir(engine))[0].ledger().tokens["cached"] > 0


def test_base_branch_moving_does_not_rebuild(engine, project):
    engine.ask("q")
    write(project, {"docs/release.md": "# Release\n\nA hotfix is approved by two maintainers.\nTags follow semver.\n"})
    commit(project, "move base")
    assert choose(engine).snapshot is not None
    assert len(store.snapshots(corpus_dir(engine))) == 1


def test_unused_snapshots_are_removed_after_seven_days(engine, project, clock):
    engine.ask("q")
    old = choose(engine).snapshot.id
    clock.advance(8 * 24 * H)
    write(project, {"docs/install.md": "new\n"})
    engine.ask("q")
    ids = [s.id for s in store.snapshots(corpus_dir(engine))]
    assert old not in ids and len(ids) == 1


def test_rebuild_is_used_by_the_next_question_then_ages_like_any_snapshot(engine, project, fake):
    write(project, {".cag-mcp.toml": "[overlay]\nmax_percent = 50\n" + PROJECT_TOML})
    engine.ask("q")
    old = choose(engine).snapshot.id
    filler = (project / "docs/filler.md").read_text()
    write(project, {"docs/filler.md": filler.replace("Filler line 40 keeps", "Filler line 40 now keeps")})
    assert choose(engine).snapshot.id == old  # a small overlay on the live snapshot is enough ...
    engine.rebuild()
    choice = choose(engine)
    assert choice.snapshot.id != old and choice.overlay.empty and "rebuild" in choice.reason  # ... until rebuild
    engine.ask("q")
    assert len(fake.calls[-1]["input"]) == 2 and choice.snapshot.ledger().pinned is False


def test_cleanup_and_inventory_tolerate_paths_that_vanish_after_listing(engine, project, monkeypatch):
    """A peer renames its `.build-*` directory, or cleanup removes a snapshot, between listing and reading."""
    engine.ask("q")
    cdir = corpus_dir(engine)
    real_iterdir = Path.iterdir

    def iterdir(self):
        entries = list(real_iterdir(self))
        return iter(entries + [self / ".build-vanished", self / "vanished0snapshot"] if self == cdir else entries)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    store.cleanup(cdir, 0.0)
    assert [s.id for s in store.snapshots(cdir)] == [choose(engine).snapshot.id]
    assert "snapshot in use" in engine.status()


def test_status_right_after_rebuild_says_the_cache_is_not_written_yet(engine):
    engine.rebuild()
    text = engine.status()
    assert "provider cache not written yet" in text and "never" not in text


def test_an_expired_snapshot_with_the_same_files_is_reused_without_rendering(engine, clock, fake, monkeypatch):
    engine.ask("q")
    first = choose(engine).snapshot.id
    clock.advance(13 * H)
    monkeypatch.setattr(store, "render_prefix", lambda files: pytest.fail("rendered again"))
    engine.ask("q")
    assert choose(engine).snapshot.id == first and fake.calls[-1]["input"][0] == fake.calls[0]["input"][0]


def test_cleanup_from_a_peer_waits_while_a_question_reads_its_candidates(engine, clock, monkeypatch):
    """A peer's cleanup between inventory and overlay calculation would remove the candidate being read."""
    import threading

    from cag_mcp import engine as engine_mod

    engine.ask("q")
    cdir = corpus_dir(engine)
    sid = choose(engine).snapshot.id
    clock.advance(6.5 * 24 * H)  # cache expired, same files: the stored prefix is reused; unused for 6.5 days
    real, peers = engine_mod._overlay_for, []

    def overlay_for(snap, sel, s):
        if not peers:

            def peer():
                with store.corpus_lock(cdir):
                    store.cleanup(cdir, clock.now + 24 * H)  # 7.5 days after the last use, unless it was touched

            peers.append(threading.Thread(target=peer))
            peers[0].start()
            peers[0].join(0.3)
            assert peers[0].is_alive(), "the peer's cleanup ran inside the question's inventory"
        return real(snap, sel, s)

    monkeypatch.setattr(engine_mod, "_overlay_for", overlay_for)
    assert engine.answer("q")["snapshot"] == sid
    peers[0].join(5)
    assert [s.id for s in store.snapshots(cdir)] == [sid]  # touched before the lock was released


def test_cleanup_also_runs_when_a_stored_prefix_is_reused(engine, project, clock):
    engine.ask("q")
    old = choose(engine).snapshot.id
    write(project, {"docs/install.md": "changed\n"})
    clock.advance(13 * H)
    engine.ask("q")
    kept = choose(engine).snapshot.id
    clock.advance(7 * 24 * H)  # `old` unused for 7 days 13 h, `kept` for 7 days: expired, same files
    assert old != kept and engine.answer("q")["snapshot"] == kept
    assert [s.id for s in store.snapshots(corpus_dir(engine))] == [kept]


def test_status_right_after_rebuilding_a_changed_checkout_shows_the_last_request(engine, project):
    old = engine.answer("q")["snapshot"]
    write(project, {"docs/install.md": "changed\n"})
    engine.rebuild()
    assert f"last request (snapshot {old})" in engine.status()


def test_the_fake_applies_a_small_diff_so_a_replaced_fact_is_quoted_and_verified(engine, project):
    write(project, {".cag-mcp.toml": "[overlay]\nmax_percent = 50\n" + PROJECT_TOML})
    filler = (project / "docs/filler.md").read_text()
    write(project, {"docs/filler.md": filler + "Port is 1234.\n"})
    first = engine.answer("What is the port?")
    write(project, {"docs/filler.md": filler + "Port is 4321.\n"})
    reply = engine.answer("What is the port?")
    assert reply["snapshot"] == first["snapshot"] and reply["overlay_bytes"] > 0
    assert "4321" in reply["answer"] and "1234" not in reply["answer"]
    assert reply["citations"][0]["quote"] == "Port is 4321." and reply["citations"][0]["verified"]


def test_an_in_project_state_dir_is_never_part_of_the_corpus(project, env, fake, clock):
    write(project, {".cag-mcp.toml": '[corpus.default]\ninclude = ["**/*"]\nrespect_gitignore = false\n'})
    eng = Engine(
        project, env=env | {"CAG_MCP_STATE_DIR": str(project / ".state")}, client_factory=lambda s: fake, clock=clock
    )
    replies = [eng.answer("How do I install?") for _ in range(3)]
    assert len({r["snapshot"] for r in replies}) == 1 and len(store.snapshots(corpus_dir(eng))) == 1
    assert all(r["usage"].cached > 0 for r in replies[1:]) and all(r["overlay_bytes"] == 0 for r in replies)
    cfg = eng._config()
    assert not any(p.startswith(".state/") for p in eng._select(cfg, cfg.corpora["default"]).files)
    assert len({c["input"][0]["content"][0]["text"] for c in fake.calls}) == 1


def test_status_lists_skipped_files_when_nothing_else_is_selected(project, engine):
    write(project, {".cag-mcp.toml": '[corpus.default]\ninclude = ["bad.md"]\n', "bad.md": b"\xff\xfe\x00bad"})
    commit(project, "bad")
    text = engine.status()
    assert "selects no files" in text and "skipped (not UTF-8): bad.md" in text


def test_state_of_every_corpus_stays_out_of_every_corpus(project, env, fake, clock):
    write(
        project,
        {
            ".cag-mcp.toml": "".join(
                f'[corpus.{n}]\ninclude = ["**/*"]\nrespect_gitignore = false\nstate_dir = "{project / d}"\n'
                for n, d in (("a", ".st-a"), ("b", "st b[1]"))
            )
        },
    )
    eng = Engine(project, env=env, client_factory=lambda s: fake, clock=clock)
    replies = [eng.answer("How do I install?", corpus) for corpus in ("a", "b", "a", "b")]
    assert replies[0]["snapshot"] == replies[2]["snapshot"] and replies[1]["snapshot"] == replies[3]["snapshot"]
    assert all(r["usage"].cached > 0 for r in replies[2:])
    prefixes = [c["input"][0]["content"][0]["text"] for c in fake.calls]
    assert not any(".st-a/" in p or "st b[1]/" in p for p in prefixes)
    status = eng.status()
    assert "files: 5," in status and ".st-a" not in status and "st b" not in status


def test_a_larger_snapshot_whose_overlay_fits_its_limits_beats_a_rebuild(project, engine, fake):
    small = engine.answer("How do I install?")["snapshot"]
    extra = "".join(f"Extra line {i} belongs only to the larger snapshot.\n" for i in range(160))
    write(project, {"docs/extra.md": extra})
    commit(project, "extra")
    large = engine.answer("How do I install?")["snapshot"]
    assert large != small
    (project / "docs/extra.md").unlink()
    edit = "".join(f"Install step {i}: run the installer again if step {i - 1} failed.\n" for i in range(14))
    write(project, {"docs/install.md": DOCS["docs/install.md"] + edit})
    commit(project, "edit")
    choice = choose(engine)
    assert choice.snapshot.id == large and not choice.overlay.empty
    assert f"snapshot in use: {large}" in engine.status()
    reply = engine.answer("How do I install?")
    assert reply["snapshot"] == large and reply["overlay_bytes"] > 0 and reply["usage"].cached > 0
    assert len(store.snapshots(corpus_dir(engine))) == 2
