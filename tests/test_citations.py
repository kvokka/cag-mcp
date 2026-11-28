from cag_mcp.citations import format_citation, locate, resolve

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
        files,
    )
    assert len(out) == 3
    assert out[0] == {"path": "docs/a.md", "quote": "Python 3.12 or later.", "verified": True, "start": 4, "end": 4}
    assert out[1]["verified"] is False and "start" not in out[1] and "not found" in out[1]["reason"]
    assert out[2]["verified"] is False and "not in the corpus" in out[2]["reason"]
    assert format_citation(out[0]) == "docs/a.md:4-4"
    assert format_citation(out[1]).startswith("docs/a.md (unverified: quote not found")
