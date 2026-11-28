"""The benchmark harness on a small fixture corpus with fixture questions, against fake clients."""

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/bench"
spec = importlib.util.spec_from_file_location("bench_run", ROOT / "benchmarks/run.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        h.update(p.relative_to(root).as_posix().encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def test_benchmark_dry_run_on_fixture_corpus(tmp_path: Path):
    corpus = tmp_path / "corpus"
    shutil.copytree(FIXTURE / "corpus", corpus)
    before = tree_hash(corpus)
    out = tmp_path / "results"
    argv = ["--corpus", str(corpus), "--questions", str(FIXTURE / "questions.jsonl")]
    argv += ["--edits", str(FIXTURE / "edits.jsonl"), "--dry-run", "--out", str(out)]
    assert bench.main(argv) == 0
    assert tree_hash(corpus) == before  # the corpus is never modified in place

    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    questions = bench.load_jsonl(FIXTURE / "questions.jsonl")
    assert len(rows) == len(bench.SYSTEMS) * len(questions)
    assert {r["system"] for r in rows} == set(bench.SYSTEMS)
    for r in rows:
        assert "error" not in r, r
        assert {"file_hit", "line_overlap"} <= r["original"].keys() and "adjudicated" in r
        assert {"uncached", "cached", "written", "output"} <= r["tokens"].keys() and "seconds" in r

    q1 = [r for r in rows if r["question"] == "q1" and r["system"] == "cag:gpt-6-luna"][0]
    assert q1["original"] == {"file_hit": True, "line_overlap": True, "verified_ratio": 1.0}
    assert q1["citations"][0]["start"] == 4

    # q5's golden set points at the wrong file: the judge accepts the right answer and the correction is logged.
    q5 = [r for r in rows if r["question"] == "q5" and r["system"] == "cag:gpt-6-luna"][0]
    assert q5["original"]["file_hit"] is False and q5["judge"]["correct"] is True
    assert q5["adjudicated"]["line_overlap"] is True
    corrections = bench.load_jsonl(out / "adjudication.jsonl")
    assert any(c["question"] == "q5" and c["added"] and c["reasoning"] for c in corrections)

    nocache = [r for r in rows if r["system"] == "full-nocache:gpt-6-luna"][0]
    assert nocache["tokens"]["cached"] == 0 and nocache["tokens"]["written"] == 0
    assert "embedding" in [r for r in rows if r["system"].startswith("naive")][0]["tokens"]

    overlay = [json.loads(line) for line in (out / "overlay.jsonl").read_text().splitlines()]
    assert sorted({r["level"] for r in overlay}) == list(bench.OVERLAY_LEVELS)
    by_level = {r["level"]: r for r in overlay if r["edit"] == "e1"}
    assert by_level[0]["overlay_bytes"] == 0 and by_level[50]["overlay_bytes"] > 0
    assert by_level[50]["changed_percent"] >= 50
    assert by_level[5]["line_overlap"] is True  # the changed fact is answered from the overlay

    report = (out / "REPORT.md").read_text()
    assert "DRY RUN" in report and "| Corpus commit |" in report and "| Claude Code |" in report
    assert "naive vector baseline (gpt-6-luna)" in report and "Overlay degradation" in report
    assert "(orig / adj)" in report and "Golden-set corrections" in report
    assert ("accuracy.png" in report) == (out / "accuracy.png").is_file()


def test_question_file_is_validated(tmp_path: Path):
    bad = tmp_path / "q.jsonl"
    bad.write_text('{"id": "x", "type": "weird", "question": "?", "expected": []}\n')
    try:
        bench.main(["--corpus", str(FIXTURE / "corpus"), "--questions", str(bad), "--dry-run", "--out", str(tmp_path)])
    except SystemExit as e:
        assert "type must be one of" in str(e)
    else:
        raise AssertionError("expected SystemExit")
