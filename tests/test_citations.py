from cag_mcp.citations import format_citation, locate, resolve
from cag_mcp.engine import Engine
from cag_mcp.fake import FakeClient

from .conftest import DOCS, commit, write

TEXT = "# Title\n\nThe installer   needs\nPython 3.12 or later.\n\n  Indented   line here.\n"


def test_single_line():
    assert locate(TEXT, "Indented line here.") == (6, 6)


def test_whitespace_normalized_across_lines():
    assert locate(TEXT, "The installer needs Python 3.12") == (3, 4)
    assert locate(TEXT, "  installer\n\tneeds  ") == (3, 3)


def test_not_found_and_empty():
    assert locate(TEXT, "Python 3.11") is None
    assert locate(TEXT, "   ") is None


def test_resolve_marks_unverified_without_lines_and_never_drops():
    files = {"docs/a.md": TEXT}
    out = resolve(
        [
            {"path": "docs/a.md", "quote": "Python 3.12 or later."},
            {"path": "./docs/a.md", "quote": "invented words"},
            {"path": "docs/missing.md", "quote": "x"},
        ],
        files.get,
    )
    assert len(out) == 3
    assert out[0] == {"path": "docs/a.md", "quote": "Python 3.12 or later.", "verified": True, "start": 4, "end": 4}
    assert out[1]["verified"] is False and "start" not in out[1] and "not found" in out[1]["reason"]
    assert out[2]["verified"] is False and "not readable" in out[2]["reason"]
    assert format_citation(out[0]) == "docs/a.md:4-4"
    assert format_citation(out[1]).startswith("docs/a.md (unverified: quote not found")


def test_citations_are_verified_against_the_file_on_disk_after_the_reply(project, env, clock):
    def answer(request):  # the file changes while the provider is answering
        write(project, {"docs/install.md": "# Install\n" + DOCS["docs/install.md"]})
        return {"answer": "Use make.", "answered": True, "citations": [{"path": "docs/install.md", "quote": "Run"}]}

    engine = Engine(project, env=env, client_factory=lambda s: FakeClient(clock=clock, answer=answer), clock=clock)
    [c] = engine.answer("How do I install?")["citations"]
    assert (c["verified"], c["start"], c["end"]) == (True, 4, 4)


def test_a_cited_file_removed_or_behind_a_symlink_is_unverified(project, env, clock, tmp_path):
    outside = tmp_path / "outside"
    write(outside, {"secret.md": "The secret is 42.\n"})

    def answer(request):
        (project / "docs/release.md").unlink()
        (project / "docs").rename(project / "docs-real")
        (project / "docs").symlink_to(outside)  # a parent directory now points outside the project
        write(outside, {"install.md": DOCS["docs/install.md"]})
        cites = [{"path": "docs/install.md", "quote": "Run"}, {"path": "docs/release.md", "quote": "hotfix"}]
        return {"answer": "x", "answered": True, "citations": cites}

    engine = Engine(project, env=env, client_factory=lambda s: FakeClient(clock=clock, answer=answer), clock=clock)
    cites = engine.answer("How do I install?")["citations"]
    assert [c["verified"] for c in cites] == [False, False]
    assert all(c["reason"] == "file not readable in the corpus" for c in cites)


def test_paths_with_xml_entities_resolve_to_their_own_files(project, engine, fake):
    write(
        project,
        {
            "docs/R&D.md": "Research budget is seven units.\n",
            "docs/R&amp;D.md": "Literal entity spending is nine units.\n",
        },
    )
    commit(project, "entities")
    for question, path, quote in (
        ("What is the research budget?", "docs/R&D.md", "Research budget is seven units."),
        ("What is the literal entity spending?", "docs/R&amp;D.md", "Literal entity spending is nine units."),
    ):
        [c] = engine.answer(question)["citations"]
        assert c == {"path": path, "quote": quote, "verified": True, "start": 1, "end": 1}
    assert 'path="docs/R&amp;amp;D.md"' in fake.calls[0]["input"][0]["content"][0]["text"]


def test_the_fake_stops_citing_a_file_the_overlay_deletes(project, engine, fake):
    write(project, {"docs/launch.md": "The launch code word is zebra.\n"})
    commit(project, "launch")
    assert engine.answer("What is the launch code word?")["citations"][0]["path"] == "docs/launch.md"
    (project / "docs/launch.md").unlink()
    commit(project, "remove launch")
    reply = engine.answer("What is the launch code word?")
    assert reply["overlay_bytes"] > 0 and reply["usage"].cached > 0
    assert all(c["path"] != "docs/launch.md" for c in reply["citations"])
