from cag_mcp.overlay import compute

OLD = {
    "keep.md": "same\n",
    "edit.md": "".join(f"line {i}\n" for i in range(40)),
    "rewrite.md": "one\ntwo\nthree\n",
    "gone.md": "bye\n",
}


def test_overlay_contents():
    current = {
        "keep.md": "same\n",
        "edit.md": OLD["edit.md"].replace("line 20\n", "line twenty\n"),
        "rewrite.md": "completely\ndifferent\n",
        "new.md": "hello\n",
    }
    ov = compute(OLD, current, whole_file_percent=50)
    assert (ov.diffs, ov.whole, ov.new, ov.deleted) == (["edit.md"], ["rewrite.md"], ["new.md"], ["gone.md"])
    assert "-line 20\n+line twenty\n" in ov.text and "--- a/edit.md" in ov.text
    assert '<file path="rewrite.md" status="changed">\ncompletely\ndifferent\n\n</file>' in ov.text
    assert '<file path="new.md" status="new">\nhello\n\n</file>' in ov.text
    assert '<deleted path="gone.md"/>' in ov.text
    assert "keep.md" not in ov.text
    assert ov.text.index("edit.md") < ov.text.index("gone.md") < ov.text.index("new.md")  # sorted by path


def test_whole_file_threshold():
    current = dict(OLD, **{"edit.md": OLD["edit.md"].replace("line 20\n", "line twenty\n")})
    assert compute(OLD, current, whole_file_percent=100).diffs == ["edit.md"]
    assert compute(OLD, current, whole_file_percent=1).whole == ["edit.md"]


def test_no_changes_gives_an_empty_overlay():
    ov = compute(OLD, dict(OLD), 50)
    assert ov.empty and ov.size == 0


def test_an_unterminated_last_line_keeps_diff_line_boundaries():
    old = "".join(f"line {i}\n" for i in range(40)) + "last old"
    ov = compute({"a.md": old}, {"a.md": old.replace("last old", "last new")}, whole_file_percent=50)
    assert ov.diffs == ["a.md"]
    assert "-last old\n\\ No newline at end of file\n+last new\n\\ No newline at end of file\n</diff>" in ov.text
