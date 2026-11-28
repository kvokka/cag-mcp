"""The benchmark harness on a small fixture corpus with fixture questions, against fake clients."""

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/bench"
spec = importlib.util.spec_from_file_location("bench_run", ROOT / "benchmarks/run.py")
bench = importlib.util.module_from_spec(spec)
sys.modules["bench_run"] = bench  # dataclasses and typing look the module up while it executes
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

    naive = [r for r in rows if r["system"].startswith("naive")]
    assert all(r["tokens"]["embedding"] > 0 and r["embedding_cost_usd"] > 0 for r in naive)
    assert all(r["cost_usd"] > r["embedding_cost_usd"] for r in naive)  # the answer plus its embeddings

    overlay = [json.loads(line) for line in (out / "overlay.jsonl").read_text().splitlines()]
    assert sorted({r["level"] for r in overlay}) == list(bench.OVERLAY_LEVELS)
    assert all("error" not in r for r in overlay)
    by_level = {r["level"]: r for r in overlay if r["edit"] == "e1"}
    assert by_level[0]["overlay_bytes"] == 0 and by_level[50]["overlay_bytes"] > 0
    for level, r in by_level.items():  # the fixture really reaches every target level
        assert level <= r["changed_percent"] <= level + 2, (level, r["changed_percent"])
    # Every level answers from the snapshot the measured questions built; its cache is read, never rewritten.
    assert len({r["snapshot"] for r in overlay}) == 1
    assert all(r["tokens"]["cached"] > 0 and r["tokens"]["written"] == 0 for r in overlay)
    assert all(r["line_overlap"] for r in overlay)  # the changed facts are answered from the overlay
    assert all(r["overlay_measured"] for r in overlay if r["level"])

    report = (out / "REPORT.md").read_text()
    assert "DRY RUN" in report and "| Corpus commit |" in report and "| Claude Code |" in report
    assert "naive vector baseline (gpt-6-luna)" in report and "Overlay degradation" in report
    assert "(orig / adj)" in report and "Golden-set corrections" in report
    assert ("accuracy.png" in report) == (out / "accuracy.png").is_file()
    assert "Warm-up" not in (out / "overlay.jsonl").read_text()
    assert "could not measure cached overlays" not in report and "| 50 |" in report and "| 2/2 |" in report


def test_an_undersized_corpus_is_reported_as_not_measuring_overlays(tmp_path: Path):
    corpus = tmp_path / "small"
    (corpus / "docs").mkdir(parents=True)
    (corpus / "docs/install.md").write_text("# Install\n\nWidget requires Python 3.12 or newer.\n")
    edit = {"id": "e1", "path": "docs/install.md", "old": "Widget requires Python 3.12 or newer."}
    edit |= {"new": "Widget requires Python 3.13 or newer.", "question": "Which Python version does Widget require?"}
    edit |= {"anchor": "Widget requires Python 3.13 or newer.", "old_fact": "3.12", "new_fact": "3.13"}
    work = tmp_path / "work"
    work.mkdir()
    rows = bench.run_overlay(work, corpus, ["**/*.md"], [edit], tmp_path, bench.BenchClient(), "")
    assert all("error" not in r and r["tokens"]["cached"] == 0 for r in rows)
    later = [r for r in rows if r["level"]]
    assert later and not any(r["overlay_measured"] for r in later)
    assert all("no cached level-0 base" in r["not_measured"] for r in later)
    (problem,) = bench.check_overlay(rows)
    assert "cache minimum" in problem
    report = bench.write_report(tmp_path, corpus, [], rows, ["cag:gpt-6-luna"], True).read_text()
    assert "could not measure cached overlays" in report and "cache minimum" in report
    # no measured row: an edited level shows no metrics instead of those of fresh snapshots
    assert all(r["file_hit"] for r in later)
    assert all(line.endswith("| 0/1 | n/a | n/a | n/a | n/a | n/a |") for line in level_rows(report, 5, 10, 25, 50))


def level_rows(report: str, *levels: int) -> list[str]:
    rows = [line for line in report.splitlines() for level in levels if line.startswith(f"| {level} | ")]
    assert len(rows) == len(levels)
    return rows


def test_an_edited_levels_metrics_count_only_its_measured_rows(tmp_path: Path):
    tokens = {"uncached": 10, "cached": 2000, "written": 0, "output": 5}
    good = {"file_hit": True, "line_overlap": True, "verified_ratio": 1.0, "changed_percent": 5}
    good |= {"states_fact": True, "quotes_fact": True}
    bad = {"file_hit": False, "line_overlap": False, "verified_ratio": 0.0, "changed_percent": 5}
    ok = {"snapshot": "s1", "overlay_bytes": 40, "tokens": tokens}
    rows = [
        {"level": 0, "snapshot": "s1", "overlay_bytes": 0, "tokens": tokens, "base_tokens": 2000}
        | good
        | {"changed_percent": 0},
        {"level": 5} | ok | good,
        {"level": 5} | ok | bad | {"snapshot": "s2"},  # a fresh snapshot: not a measured overlay
    ]
    (tmp_path / "corpus").mkdir()
    report = bench.write_report(tmp_path, tmp_path / "corpus", [], rows, ["cag:gpt-6-luna"], True).read_text()
    assert level_rows(report, 5)[0] == "| 5 | 5 | 2 | 0 | 1/2 | 100% | 100% | 100% | 100% | 100% |"
    assert level_rows(report, 0)[0].endswith("| base | 100% | 100% | 100% | 100% | 100% |")
    assert "| verified citations (mean of per-answer ratios) |" in report


def test_a_failed_level_0_or_a_drifting_row_is_not_a_measured_overlay():
    tokens = {"uncached": 10, "cached": 2000, "written": 0, "output": 5}
    ok = {"snapshot": "s1", "overlay_bytes": 40, "tokens": tokens}
    rows = [{"level": 0, "error": "provider down"}, {"level": 5} | ok]
    assert "level-0 request failed" in bench.check_overlay(rows)[0] and rows[1]["overlay_measured"] is False
    rows = [
        {"level": 0, "snapshot": "s1", "overlay_bytes": 0, "tokens": tokens, "base_tokens": 2000},
        {"level": 5} | ok,
        {"level": 10} | ok | {"snapshot": "s2"},
        {"level": 25} | ok | {"overlay_bytes": 0},
        {"level": 50} | ok | {"tokens": tokens | {"cached": 0, "written": 2000}},
        {"level": 50} | ok | {"tokens": tokens | {"cached": 1024, "written": 976}},  # only part of the base
    ]
    assert bench.check_overlay(rows) == []
    assert [r["overlay_measured"] for r in rows[1:]] == [True, False, False, False, False]
    assert "another snapshot" in rows[2]["not_measured"] and "no overlay" in rows[3]["not_measured"]
    assert "nothing was read" in rows[4]["not_measured"]
    assert (
        rows[5]["not_measured"]
        == "only part of the cached base was read (1,024 of the 2,000 tokens the provider counts up to its cache "
        "breakpoint)"
    )


def capped_client(cap: int, edited_only: bool = False) -> bench.BenchClient:
    """The fixture's client with every cache read and write (with `edited_only`, those of requests that send an
    overlay) capped at `cap` tokens, the rest reported as uncached input."""
    client = bench.BenchClient()
    create = client._create

    def capped(**req):
        out = create(**req)
        if edited_only and len(req["input"]) < 3:  # the base, the question: no overlay
            return out
        d = out.usage.input_tokens_details
        d.cached_tokens = min(d.cached_tokens, cap)
        w = d.cache_write_tokens_details
        d.cache_write_tokens = min(d.cache_write_tokens, cap)
        w.ttl_12h_tokens, w.ttl_30m_tokens = min(w.ttl_12h_tokens, cap), min(w.ttl_30m_tokens, cap)
        return out

    client.responses.create = capped
    return client


@pytest.mark.parametrize("cap", [1_024, 1_512])
def test_an_overlay_base_not_shown_whole_counts_no_edited_row(tmp_path: Path, cap: int):
    # The fixture caches 2,012 base tokens; here every write and read reports at most `cap` of them, and the rest as
    # uncached input (1,512: 500 uncached base tokens, fewer than a question's bytes and schema could pass for). The
    # most level 0 cached is then no evidence of the size of the base; only the provider's count of the prefix is.
    edits = bench.load_jsonl(FIXTURE / "edits.jsonl")
    rows = bench.run_overlay(tmp_path / "w", FIXTURE / "corpus", ["**/*.md"], edits, tmp_path, capped_client(cap), "")
    assert all(r["base_tokens"] == 2_012 for r in rows if r["level"] == 0)
    later = [r for r in rows if r["level"]]
    assert all("error" not in r and r["tokens"]["cached"] == cap for r in later)  # the raw usage is kept
    assert not any(r["overlay_measured"] for r in later)
    assert all(r["not_measured"] == "no cached level-0 base" for r in later)
    (problem,) = bench.check_overlay(rows)
    assert (
        "no level-0 request read or wrote as many tokens as the provider counts in it up to its cache breakpoint"
        in problem
    )
    report = bench.write_report(tmp_path, FIXTURE / "corpus", [], rows, ["cag:gpt-6-luna"], True).read_text()
    assert "could not measure cached overlays" in report
    assert all(line.endswith("| 0/2 | n/a | n/a | n/a | n/a | n/a |") for line in level_rows(report, 5, 10, 25, 50))
    # the control: the whole base, measured at every edited level
    rows = bench.run_overlay(tmp_path / "w2", FIXTURE / "corpus", ["**/*.md"], edits, tmp_path, bench.BenchClient(), "")
    assert bench.check_overlay(rows) == [] and all(r["overlay_measured"] for r in rows if r["level"])
    # the control: the whole base at level 0, then edited reads of only `cap` of its 2,012 tokens
    client = capped_client(cap, edited_only=True)
    rows = bench.run_overlay(tmp_path / "w3", FIXTURE / "corpus", ["**/*.md"], edits, tmp_path, client, "")
    assert bench.check_overlay(rows) == []
    later = [r for r in rows if r["level"]]
    assert all(f"only part of the cached base was read ({cap:,} of the 2,012" in r["not_measured"] for r in later)
    report = bench.write_report(tmp_path, FIXTURE / "corpus", [], rows, ["cag:gpt-6-luna"], True).read_text()
    assert all(line.endswith("| 0/2 | n/a | n/a | n/a | n/a | n/a |") for line in level_rows(report, 5, 10, 25, 50))


def test_overlay_run_makes_no_warm_up_call(tmp_path: Path):
    edits = bench.load_jsonl(FIXTURE / "edits.jsonl")
    client = bench.BenchClient()
    rows = bench.run_overlay(tmp_path, FIXTURE / "corpus", ["**/*.md"], edits, tmp_path, client, "")
    assert len(client.calls) == len(rows) == len(bench.OVERLAY_LEVELS) * len(edits)  # one call per question
    level0 = [r for r in rows if r["level"] == 0]
    assert level0[0]["tokens"]["written"] > 0 and level0[1]["tokens"]["cached"] > 0  # measured traffic wrote it
    assert len({r["snapshot"] for r in rows}) == 1


def test_edits_and_padding_stay_inside_the_selected_copy(tmp_path: Path):
    corpus = tmp_path / "corpus"
    shutil.copytree(FIXTURE / "corpus", corpus)
    outside = tmp_path / "outside.md"
    outside.write_text("Widget requires Python 3.12 or newer.\n")
    (corpus / "docs" / "link.md").symlink_to(outside)
    (corpus / "linked").symlink_to(tmp_path, target_is_directory=True)
    before, outside_before = tree_hash(corpus), outside.read_text()

    work = tmp_path / "work"
    work.mkdir()
    root = bench.copy_corpus(corpus, work, ["**/*.md"])
    assert not any(p.is_symlink() for p in root.rglob("*")) and not (root / "docs/link.md").exists()
    files = bench.select(root, ("**/*.md",), (), False).files
    edit = {"id": "x", "old": "Widget requires Python 3.12 or newer.", "new": "changed", "anchor": "changed"}
    edit |= {"old_fact": "3.12", "new_fact": "changed"}
    for bad in (str(outside), "../outside.md", "docs/../../outside.md", "docs/link.md", "linked/outside.md"):
        with pytest.raises(SystemExit, match="not a selected regular file"):
            bench.apply_edits(root, files, [edit | {"path": bad}], 5)
    new = bench.apply_edits(root, files, [edit | {"path": "docs/install.md"}], 50)
    assert set(new) == set(files) and "changed" in (root / "docs/install.md").read_text()
    assert bench.changed_bytes(files, new) >= sum(len(t.encode()) for t in files.values()) / 2
    assert tree_hash(corpus) == before and outside.read_text() == outside_before


ENVELOPE = {
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "duration_ms": 8123,
    "duration_api_ms": 7012,
    "num_turns": 3,
    "result": "Widget requires Python 3.12 or newer, see docs/install.md.",
    "session_id": "0b9c6f0e-2d1c-4f7e-9d43-0f6f2b8f1e11",
    "total_cost_usd": 0.0123,
    "usage": {
        "input_tokens": 12,
        "cache_creation_input_tokens": 3456,
        "cache_read_input_tokens": 7890,
        "output_tokens": 210,
    },
    "permission_denials": [],
}


class FakeRun:
    """Stands in for subprocess.run inside benchmarks/run.py and records each call."""

    def __init__(self, *outputs):
        self.outputs, self.calls = list(outputs), []

    def __call__(self, args, **kw):
        self.calls.append((args, kw))
        code, stdout, stderr = self.outputs.pop(0)
        return subprocess.CompletedProcess(args, code, stdout=stdout, stderr=stderr)


def _systems(tmp_path: Path) -> "bench.Systems":
    work = tmp_path / "work"
    work.mkdir()
    root = bench.copy_corpus(FIXTURE / "corpus", work, ["**/*.md"])
    return bench.Systems(work, root, ["**/*.md"], bench.BenchClient(), bench.real_claude, "")


def test_claude_runs_read_only_and_both_callers_read_structured_output(tmp_path: Path, monkeypatch):
    sys_ = _systems(tmp_path)
    answer = {
        "answer": "Python 3.12 or newer.",
        "answered": True,
        "citations": [{"path": "docs/install.md", "quote": "Widget requires Python 3.12 or newer."}],
    }
    verdict = {"correct": True, "reasoning": "the cited line states it"}
    run = FakeRun(
        (0, json.dumps(ENVELOPE | {"structured_output": answer}), ""),
        (0, json.dumps(ENVELOPE | {"structured_output": verdict, "result": "Correct."}), ""),
    )
    monkeypatch.setattr(bench.subprocess, "run", run)

    r = sys_.ask("grep:haiku", "Which Python version does Widget require?")
    assert r["citations"][0]["verified"] is True and r["citations"][0]["start"] == 4
    assert r["tokens"] == {"uncached": 12, "cached": 7890, "written": 3456, "output": 210}
    assert r["cost_usd"] == 0.0123
    q = {"id": "q", "type": "direct", "question": "?", "expected": []}
    assert bench.judge(bench.real_claude, sys_.claude_dir, sys_.files, q, r) == verdict

    for (args, kw), model in zip(run.calls, ("claude-haiku-5-5", "claude-opus-5-5"), strict=True):
        assert args[:4] == ["claude", "-p", "--model", model]
        flag = {a: args[i + 1] for i, a in enumerate(args[:-1]) if a.startswith("--")}
        assert flag["--tools"] == "Read,Grep,Glob" and flag["--permission-mode"] == "dontAsk"
        assert flag["--output-format"] == "json" and "--strict-mcp-config" in args
        assert flag["--disallowedTools"] == "mcp__*" and "--allowedTools" not in args
        assert "--restricted" in args and "--safe-mode" in args  # no local settings, hooks or customizations
        json.loads(flag["--json-schema"])
        assert kw["cwd"] == sys_.claude_dir and kw["input"].strip()  # the prompt on stdin, the clean copy as the cwd
    assert '"correct"' in dict(zip(run.calls[1][0], run.calls[1][0][1:], strict=False))["--json-schema"]


def test_broad_masks_copy_no_claude_settings_and_measure_no_generated_config(tmp_path: Path, monkeypatch):
    corpus = tmp_path / "corpus"
    shutil.copytree(FIXTURE / "corpus", corpus)
    for rel in (".claude/settings.json", "docs/.claude/settings.local.json", ".cag-mcp.toml"):
        (corpus / rel).parent.mkdir(parents=True, exist_ok=True)
        (corpus / rel).write_text('{"hooks": {"PreToolUse": []}, "permissions": {"allow": ["Read(//**)"]}}\n')
    (corpus / ".git").write_text("gitdir: /elsewhere/.git/worktrees/corpus\n")  # a worktree's pointer file
    work = tmp_path / "work"
    work.mkdir()
    root = bench.copy_corpus(corpus, work, ["**/*"])
    assert not list(root.rglob(".claude")) and not (root / ".cag-mcp.toml").exists() and not (root / ".git").exists()
    assert (root / "docs/install.md").is_file()
    sys_ = bench.Systems(work, root, ["**/*"], bench.BenchClient(), bench.real_claude, "")
    sys2 = bench.Systems(work, root, ["**/*"], bench.BenchClient(), None, "")
    assert ".cag-mcp.toml" not in sys2.files and ".cag-mcp.toml" not in bench.render_prefix(sys2.files)[0].decode()

    answer = {"answer": "3.12.", "answered": True, "citations": [{"path": "docs/install.md", "quote": "3.12"}]}
    seen, real_run = [], subprocess.run

    def run(args, **kw):  # records what each caller's working directory holds when claude starts
        if args[0] != "claude":  # the engine's own git calls go through the same module
            return real_run(args, **kw)
        seen.append((args, kw["cwd"], sorted(p.relative_to(kw["cwd"]).as_posix() for p in kw["cwd"].rglob("*"))))
        out = answer if "claude-opus-5-5" not in args else {"correct": False, "reasoning": "no"}
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(ENVELOPE | {"structured_output": out}), stderr="")

    monkeypatch.setattr(bench.subprocess, "run", run)
    q = {"id": "q", "type": "direct", "question": "Which Python version?", "expected": [{"path": "nowhere.md"}]}
    rows = bench.run_questions(sys_, ["cag:gpt-6-luna", "grep:sonnet"], [q], tmp_path, bench.real_claude)
    assert (root / ".cag-mcp.toml").is_file() and all("error" not in r for r in rows)  # the CAG question ran first
    for m in (work / "state").rglob("manifest.json"):
        assert set(json.loads(m.read_text())["files"]) == set(sys_.files)
    models = [args[args.index("--model") + 1] for args, _, _ in seen]
    assert models == ["claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]  # judge, grep agent, judge
    for args, cwd, contents in seen:  # every caller: restricted to a clean copy of exactly the selected files
        assert {"--restricted", "--safe-mode", "--strict-mcp-config"} <= set(args) and cwd == sys_.claude_dir
        assert {c for c in contents if (cwd / c).is_file()} == set(sys_.files)
        assert not any(c == ".cag-mcp.toml" or c.startswith((".claude", ".git")) or "/.claude" in c for c in contents)


@pytest.mark.parametrize(
    "answer",
    [
        {"answer": "Yes.", "answered": "false", "citations": []},
        {"answer": "Yes.", "answered": True, "citations": ["docs/install.md"]},
        {"answer": "Yes.", "answered": True, "citations": [{"path": "docs/install.md", "quote": 3}]},
        {"answer": "Yes.", "answered": True},
        {"answer": 1, "answered": True, "citations": []},
    ],
)
def test_the_grep_agent_rejects_malformed_structured_output(tmp_path: Path, monkeypatch, answer):
    sys_ = _systems(tmp_path)
    monkeypatch.setattr(bench.subprocess, "run", FakeRun((0, json.dumps(ENVELOPE | {"structured_output": answer}), "")))
    with pytest.raises(bench.ClaudeError, match="does not match"):
        sys_.ask("grep:haiku", "?")


@pytest.mark.parametrize(
    "output",
    [
        (0, json.dumps(ENVELOPE | {"structured_output": {"correct": True, "reasoning": ["x"]}}), ""),
        (0, json.dumps(ENVELOPE | {"structured_output": {"correct": "true", "reasoning": "x"}}), ""),
        (1, "", "Error: unknown option"),
        (0, "not json", ""),
        (0, json.dumps(ENVELOPE | {"is_error": True, "result": "Not logged in"}), ""),
        (0, json.dumps(ENVELOPE | {"subtype": "error_max_turns"}), ""),
        (0, json.dumps(ENVELOPE), ""),  # no structured_output
        (0, json.dumps(ENVELOPE | {"structured_output": {"correct": "yes"}}), ""),
    ],
)
def test_claude_failures_are_errors_not_verdicts(tmp_path: Path, monkeypatch, output):
    sys_ = _systems(tmp_path)
    monkeypatch.setattr(bench.subprocess, "run", FakeRun(output))
    q = {"id": "q", "type": "direct", "question": "?", "expected": []}
    with pytest.raises(bench.ClaudeError):
        bench.judge(bench.real_claude, sys_.corpus, sys_.files, q, {"answer": "a", "citations": []})


class StubSystems:
    """Fixed answers per system, for adjudication tests."""

    def __init__(self, files, answers, corpus):
        self.files, self.answers, self.claude_dir, self.key = files, answers, corpus, ""

    def ask(self, system, question):
        answer = self.answers[system]
        if isinstance(answer, Exception):
            raise answer
        return dict(answer)


def test_correcting_an_unanswered_question_rescores_every_system(tmp_path: Path):
    files = {"docs/k8s.md": "Intro.\nWidget ships a Kubernetes operator.\n"}
    cite = {
        "path": "docs/k8s.md",
        "quote": "Widget ships a Kubernetes operator.",
        "verified": True,
        "start": 2,
        "end": 2,
    }
    answers = {
        "a": {"answer": "Yes.", "answered": True, "citations": [cite]},
        "b": {"answer": "Not in the docs.", "answered": False, "citations": []},
        "c": {"answer": "Yes.", "answered": True, "citations": [cite]},
        "broken": RuntimeError("provider down"),
    }
    judged = []

    def claude(args, cwd, prompt):
        judged.append(prompt)
        return bench._envelope({"correct": True, "reasoning": "the operator is documented"})

    q = {"id": "q4", "type": "unanswered", "question": "Kubernetes operator?", "expected": []}
    rows = bench.run_questions(StubSystems(files, answers, tmp_path), list(answers), [q], tmp_path, claude)
    by = {r["system"]: r for r in rows}
    assert by["b"]["original"]["line_overlap"] is True and by["b"]["adjudicated"]["line_overlap"] is False
    assert by["c"]["original"]["line_overlap"] is False and by["c"]["adjudicated"]["line_overlap"] is True
    assert by["a"]["adjudicated"]["line_overlap"] is True
    assert "error" in by["broken"] and by["broken"]["adjudicated"]["line_overlap"] is False
    assert "judge" not in by["broken"] and "judge" not in by["b"]  # only answered mismatches are judged
    log = bench.load_jsonl(tmp_path / "adjudication.jsonl")
    assert [(v["system"], v["outcome"]) for v in log] == [("a", "changed"), ("c", "already")]
    assert log[0]["note"] and all(v["reasoning"] for v in log)


def accepted_log(out: Path, outcome: str = "changed") -> list[dict]:
    return [v for v in bench.load_jsonl(out / "adjudication.jsonl") if v["outcome"] == outcome]


def test_an_accepted_abstention_rescores_every_system(tmp_path: Path):
    files = {"docs/a.md": "Intro.\nThe limit was removed in 2.0.\n"}
    cite = {"path": "docs/a.md", "quote": "The limit was removed in 2.0.", "verified": True, "start": 2, "end": 2}
    intro = {"path": "docs/a.md", "quote": "Intro.", "verified": True, "start": 1, "end": 1}
    answers = {
        "right": {"answer": "100.", "answered": True, "citations": [cite]},
        # quotes the expected line while explaining that the docs give no answer: a mismatch all the same
        "abstains": {"answer": "The docs no longer say.", "answered": False, "citations": [intro]},
        "also-abstains": {"answer": "Not documented.", "answered": False, "citations": []},
    }
    judged = []

    def claude(args, cwd, prompt):  # accepts abstentions only: the documented limit is gone
        judged.append(prompt)
        ok = '"answered": false' in prompt
        return bench._envelope({"correct": ok, "reasoning": "the limit is no longer documented" if ok else "no"})

    q = {"id": "q", "type": "direct", "question": "What is the limit?", "expected": [{"path": "docs/a.md"}]}
    q["expected"][0]["anchor"] = "Intro."
    rows = bench.run_questions(StubSystems(files, answers, tmp_path), list(answers), [q], tmp_path, claude)
    by = {r["system"]: r for r in rows}
    assert len(judged) == 3 and by["abstains"]["judge"]["correct"] and not by["right"]["judge"]["correct"]
    assert by["abstains"]["original"] == {"file_hit": False, "line_overlap": False, "verified_ratio": 1.0}
    assert by["abstains"]["adjudicated"]["line_overlap"]
    assert by["also-abstains"]["adjudicated"]["line_overlap"] is True
    assert by["right"]["adjudicated"]["line_overlap"] is False  # rescored against the corrected golden set
    (correction,) = accepted_log(tmp_path)
    assert correction["system"] == "abstains" and "abstention" in correction["note"] and correction["reasoning"]


@pytest.mark.parametrize("order", [1, -1], ids=["abstention-first", "answer-first"])
def test_conflicting_answerability_verdicts_keep_the_original_answerability(tmp_path: Path, order: int):
    files = {"docs/a.md": "Intro.\nThe limit is 100.\nSee also: limits.\n"}
    line = {"path": "docs/a.md", "verified": True}
    answers = {
        "abstains": {"answer": "Not documented.", "answered": False, "citations": []},
        "elsewhere": {"answer": "100.", "answered": True, "citations": [line | {"quote": "See also", "start": 3}]},
        "right": {"answer": "100.", "answered": True, "citations": [line | {"quote": "100", "start": 2}]},
    }
    for a in answers.values():
        for c in a["citations"]:
            c["end"] = c["start"]

    def claude(args, cwd, prompt):  # a lenient judge: it accepts the abstention and the other answer alike
        return bench._envelope({"correct": True, "reasoning": "acceptable"})

    q = {"id": "q", "type": "direct", "question": "Limit?", "expected": [{"path": "docs/a.md", "anchor": "100."}]}
    systems = list(answers)[::order]
    rows = bench.run_questions(StubSystems(files, answers, tmp_path), systems, [q], tmp_path, claude)
    by = {r["system"]: r for r in rows}
    assert by["abstains"]["judge"]["correct"] and by["elsewhere"]["judge"]["correct"]
    assert "judge" not in by["right"] and by["right"]["original"]["line_overlap"]
    assert by["right"]["adjudicated"]["line_overlap"]  # the golden set stays answerable, its source still counts
    assert by["elsewhere"]["adjudicated"]["line_overlap"] and not by["abstains"]["adjudicated"]["line_overlap"]
    log = {v["system"]: v for v in bench.load_jsonl(tmp_path / "adjudication.jsonl")}
    assert log["abstains"]["outcome"] == "declined" and "both an answer and an abstention" in log["abstains"]["note"]
    assert log["elsewhere"]["outcome"] == "changed" and log["elsewhere"]["added"][0]["anchor"] == "See also"
    assert all(v["reasoning"] for v in log.values())


def test_an_accepted_answer_without_a_resolvable_citation_leaves_an_unanswered_question_unanswered(tmp_path: Path):
    files = {"docs/a.md": "Intro.\n"}
    answers = {
        "uncited": {"answer": "Yes.", "answered": True, "citations": []},
        "unverified": {"answer": "Yes.", "answered": True, "citations": [{"path": "docs/a.md", "quote": "No such"}]},
        "abstains": {"answer": "Not documented.", "answered": False, "citations": []},
    }

    def claude(args, cwd, prompt):
        return bench._envelope({"correct": True, "reasoning": "acceptable"})

    q = {"id": "q", "type": "unanswered", "question": "Operator?", "expected": []}
    rows = bench.run_questions(StubSystems(files, answers, tmp_path), list(answers), [q], tmp_path, claude)
    by = {r["system"]: r for r in rows}
    assert by["abstains"]["adjudicated"]["line_overlap"] and "judge" not in by["abstains"]
    assert not by["uncited"]["adjudicated"]["line_overlap"] and not by["unverified"]["adjudicated"]["line_overlap"]
    log = bench.load_jsonl(tmp_path / "adjudication.jsonl")
    assert [(v["system"], v["outcome"]) for v in log] == [("uncited", "declined"), ("unverified", "declined")]
    assert all("stays unanswered" in v["note"] for v in log)


def test_duplicate_question_ids_are_refused_before_any_system_is_asked(tmp_path: Path):
    asked = []

    class Recording(StubSystems):
        def ask(self, system, question):
            asked.append(question)
            return super().ask(system, question)

    q = {"type": "direct", "question": "?", "expected": [{"path": "docs/a.md", "anchor": "One."}]}
    questions = [q | {"id": "q1"}, q | {"id": "dup"}, q | {"id": "dup", "question": "again?"}]
    with pytest.raises(SystemExit, match="duplicate question ids: dup"):
        bench.validate_questions(questions)
    answers = {"a": {"answer": "One.", "answered": True, "citations": []}}
    with pytest.raises(SystemExit, match="dup"):
        bench.run_questions(Recording({}, answers, tmp_path), ["a"], questions, tmp_path, bench.fake_claude)
    assert asked == []


def test_a_failed_judge_is_recorded_and_changes_nothing(tmp_path: Path):
    files = {"docs/a.md": "One.\nTwo.\n"}
    cite = {"path": "docs/a.md", "quote": "Two.", "verified": True, "start": 2, "end": 2}
    answers = {"a": {"answer": "Two.", "answered": True, "citations": [cite], "seconds": 1.0}}

    def claude(args, cwd, prompt):
        raise bench.ClaudeError("claude exited with 1: boom")

    q = {"id": "q", "type": "direct", "question": "?", "expected": [{"path": "docs/a.md", "anchor": "One."}]}
    (row,) = bench.run_questions(StubSystems(files, answers, tmp_path), ["a"], [q], tmp_path, claude)
    assert row["judge"] == {"error": "claude exited with 1: boom"}
    assert row["adjudicated"] == row["original"] and not (tmp_path / "adjudication.jsonl").read_text()
    report = bench.write_report(tmp_path, tmp_path, [row], [], ["a"], True).read_text()
    assert "1 mismatches went to the judge; 1 got no verdict (the judge failed)" in report


def test_failed_rows_do_not_look_fast_or_cheap():
    ok = {"system": "s", "original": {"file_hit": True, "line_overlap": True}, "seconds": 9.0, "cost_usd": 0.5}
    ok |= {"adjudicated": ok["original"], "tokens": {"uncached": 10}}
    failed = {"system": "s", "error": "boom", "original": {"file_hit": False, "line_overlap": False}}
    failed |= {"adjudicated": failed["original"], "seconds": 0.0}
    (t,) = bench.summary([ok, failed, failed], ["s"])
    assert t["errors"] == 2 and t["original_line_overlap"] == "33%"
    assert t["median_seconds"] == 9.0 and t["cost_usd"] == 0.5 and t["tokens"]["uncached"] == 10
    assert t["cost_partial"]  # the failed rows' billing is unknown: 0.5 is a known subtotal
    (t,) = bench.summary([failed], ["s"])
    assert t["median_seconds"] is None and t["cost_usd"] is None


def test_chart_png_in_the_chart_enabled_run(tmp_path: Path):
    pytest.importorskip("matplotlib", reason="run with `uv run --group charts pytest` to check the chart")
    table = bench.summary([], ["cag:gpt-6-luna"])
    assert bench.chart(table, tmp_path / "accuracy.png") == "![accuracy by system](accuracy.png)"
    assert (tmp_path / "accuracy.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_question_file_is_validated(tmp_path: Path):
    bad = tmp_path / "q.jsonl"
    bad.write_text('{"id": "x", "type": "weird", "question": "?", "expected": []}\n')
    try:
        bench.main(["--corpus", str(FIXTURE / "corpus"), "--questions", str(bad), "--dry-run", "--out", str(tmp_path)])
    except SystemExit as e:
        assert "type must be one of" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def test_the_vector_index_is_kept_only_once_every_batch_succeeded(tmp_path: Path):
    sys_ = _systems(tmp_path)
    healthy = sys_.client.embeddings.create
    calls = []

    def flaky(model, input):
        calls.append(len(input))
        if len(calls) == 1:
            raise openai.OpenAIError("connection reset")
        return healthy(model=model, input=input)

    sys_.client.embeddings = type("E", (), {"create": staticmethod(flaky)})()
    q = {"id": "q", "type": "direct", "question": "Which Python version does Widget require?", "expected": []}

    def no_judge(args, cwd, prompt):
        raise bench.ClaudeError("no judge in this test")

    first, second = bench.run_questions(sys_, ["naive-vector:gpt-6-luna"], [q, q | {"id": "q2"}], tmp_path, no_judge)
    assert "error" in first and "error" not in second and second["answer"]
    assert second["tokens"]["embedding"] > 0 and sys_._chunks and all("vec" in c for c in sys_._chunks)


def test_every_system_cites_escaped_and_literal_entity_paths(tmp_path: Path):
    corpus = tmp_path / "corpus"
    (corpus / "docs").mkdir(parents=True)
    (corpus / "docs/R&D.md").write_text("# Budget\n\nResearch budget is seven units.\n")
    (corpus / "docs/R&amp;D.md").write_text("# Entities\n\nLiteral entity spending is nine units.\n")
    work = tmp_path / "work"
    work.mkdir()
    root = bench.copy_corpus(corpus, work, ["**/*.md"])
    sys_ = bench.Systems(work, root, ["**/*.md"], bench.BenchClient(), bench.fake_claude, "")
    questions = [
        {"id": "rd", "type": "direct", "question": "What is the research budget?"}
        | {"expected": [{"path": "docs/R&D.md", "anchor": "Research budget is seven units."}]},
        {"id": "amp", "type": "direct", "question": "What is the literal entity spending?"}
        | {"expected": [{"path": "docs/R&amp;D.md", "anchor": "Literal entity spending is nine units."}]},
    ]
    systems = ["cag:gpt-6-luna", "naive-vector:gpt-6-luna", "full-nocache:gpt-6-luna", "grep:sonnet"]
    rows = bench.run_questions(sys_, systems, questions, tmp_path, bench.fake_claude)
    assert len(rows) == 8
    for r in rows:
        want = {"rd": "docs/R&D.md", "amp": "docs/R&amp;D.md"}[r["question"]]
        assert [(c["path"], c["verified"], c["start"]) for c in r["citations"]] == [(want, True, 3)], r
        assert r["original"]["file_hit"] and r["original"]["line_overlap"], r


def test_median_latency_is_the_median_of_successful_rows():
    rows = [
        {"system": "s", "original": {"file_hit": True, "line_overlap": True}, "seconds": s, "cost_usd": 0.1}
        for s in (0.8, 0.2)
    ]
    for r in rows:
        r["adjudicated"] = r["original"]
    (t,) = bench.summary(rows, ["s"])
    assert t["median_seconds"] == 0.5


def test_a_failed_answer_keeps_the_embeddings_it_billed_and_stays_out_of_latency(tmp_path: Path):
    sys_ = _systems(tmp_path)
    healthy, used = sys_.client.responses.create, []
    embed = sys_.client.embeddings.create

    def counted(model, input):
        out = embed(model=model, input=input)
        used.append(out.usage.prompt_tokens)
        return out

    def fails_once(**request):
        if not sys_.client.calls and not getattr(fails_once, "done", False):
            fails_once.done = True
            raise openai.OpenAIError("generation failed")
        return healthy(**request)

    sys_.client.embeddings = type("E", (), {"create": staticmethod(counted)})()
    sys_.client.responses = type("R", (), {"create": staticmethod(fails_once)})()
    q = {"id": "q", "type": "direct", "question": "Which Python version does Widget require?", "expected": []}

    def no_judge(args, cwd, prompt):
        raise bench.ClaudeError("no judge in this test")

    system = "naive-vector:gpt-6-luna"
    first, second = bench.run_questions(sys_, [system], [q, q | {"id": "q2"}], tmp_path, no_judge)
    index, q1, q2 = used
    assert "error" in first and "error" not in second  # the second answer reused the index built for the first
    assert first["tokens"] == {"embedding": index + q1} and second["tokens"]["embedding"] == q2
    assert first["cost_usd"] == bench.provider.embedding_cost_usd(index + q1)
    (t,) = bench.summary([first, second], [system])
    assert t["tokens"]["embedding"] == index + q1 + q2 and t["errors"] == 1
    assert t["cost_usd"] == pytest.approx(second["cost_usd"] + first["cost_usd"], abs=1e-6)
    assert t["median_seconds"] == second["seconds"]
    assert t["cost_partial"]  # the failed generation's billing is unknown: the cost is a known subtotal


def test_padding_keeps_a_multiline_fact_whole_and_a_citation_of_it_overlaps(tmp_path: Path):
    corpus = tmp_path / "corpus"
    (corpus / "docs").mkdir(parents=True)
    filler = "".join(f"Filler line {i} of the limits page.\n" for i in range(40))
    (corpus / "docs/limits.md").write_text("# Limits\n\nOld limit.\n" + filler)
    work = tmp_path / "work"
    work.mkdir()
    root = bench.copy_corpus(corpus, work, ["**/*.md"])
    files = bench.select(root, ("**/*.md",), (), False).files
    edit = {"id": "e", "path": "docs/limits.md", "old": "Old limit.", "new": "New limit.\nIt is 12."}
    edit |= {"question": "What is the limit?", "anchor": "New limit. It is 12.", "old_fact": "Old", "new_fact": "12"}
    new = bench.apply_edits(root, files, [edit], 5)
    lines = new["docs/limits.md"].splitlines()
    assert lines[2:4] == ["New limit.", "It is 12."] and any(x.endswith("(revised)") for x in lines)
    q = {"type": "direct", "expected": [{"path": "docs/limits.md", "anchor": edit["anchor"]}]}
    expected = bench.expected_ranges(q, new)
    assert expected == [("docs/limits.md", 3, 4)]
    cite = {"path": "docs/limits.md", "quote": "New limit. It is 12.", "verified": True, "start": 3, "end": 4}
    assert bench.score(q, {"answered": True, "citations": [cite]}, expected)["line_overlap"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (  # the fact replaced by itself: padding alone would make every level look edited
            {"new": "Widget requires Python 3.12 or newer.", "anchor": "Widget requires Python 3.12 or newer."},
            "its `new` text is its `old` text",
        ),
        (  # whitespace aside, the same fact
            {"new": "Widget requires  Python 3.12\nor newer.", "anchor": "Widget requires Python"},
            "its `new` text is its `old` text",
        ),
        (  # an anchor both versions share: a quote of the old fact would match it
            {"anchor": "Widget requires Python"},
            "is also part of its `old` text",
        ),
        (  # the old fact left in place, with incidental text added as the anchor
            {"new": "Widget requires Python 3.12 or newer. See the index.", "anchor": "See the index."},
            "keeps the whole `old` text",
        ),
        (  # the requirement kept at 3.12, its punctuation changed and an aside added as the anchor
            {"new": "Widget requires Python 3.12 or newer! See the index.", "anchor": "See the index."},
            "its `old_fact` `3.12` must be part of its `old` text and not of its `new` one",
        ),
        (  # the same edit, with the punctuation named as the old fact: 3.13 is in neither the anchor nor the text
            {
                "new": "Widget requires Python 3.12 or newer! See the index.",
                "anchor": "See the index.",
                "old_fact": "3.12 or newer.",
            },
            "its `new_fact` `3.13` must be part of its anchor",
        ),
        ({"old_fact": " "}, "no `old_fact`"),  # no fact the question asks about
    ],
    ids=[
        "no-op",
        "no-op-whitespace",
        "shared-anchor",
        "old-kept",
        "punctuation-aside",
        "punctuation-as-fact",
        "no-fact",
    ],
)
def test_an_edit_that_does_not_change_the_scored_fact_is_refused_before_any_request(tmp_path: Path, change, message):
    edit = bench.load_jsonl(FIXTURE / "edits.jsonl")[0] | change
    client = bench.BenchClient()
    with pytest.raises(SystemExit, match=f"edit e1: .*{message}"):
        bench.run_overlay(tmp_path, FIXTURE / "corpus", ["**/*.md"], [edit], tmp_path, client, "")
    assert client.calls == []
    # the control: the genuine 3.12 to 3.13 edit runs and scores 3.13 at the edited levels
    rows = bench.run_overlay(
        tmp_path / "w",
        FIXTURE / "corpus",
        ["**/*.md"],
        bench.load_jsonl(FIXTURE / "edits.jsonl")[:1],
        tmp_path,
        client,
        "",
    )
    assert all("error" not in r and r["line_overlap"] for r in rows) and client.calls
    assert all("3.13" in r["answer"] for r in rows if r["level"])


def test_an_overlay_level_whose_expected_fact_is_missing_is_refused(tmp_path: Path):
    edit = bench.load_jsonl(FIXTURE / "edits.jsonl")[0] | {"anchor": "Widget requires Python 4."}
    client = bench.BenchClient()
    with pytest.raises(SystemExit, match="anchor `Widget requires Python 4.` is not part of its `new` text"):
        bench.run_overlay(tmp_path, FIXTURE / "corpus", ["**/*.md"], [edit], tmp_path, client, "")
    assert client.calls == []  # every level is checked before the first request


def test_an_edit_whose_anchor_also_precedes_the_replaced_text_is_refused_before_any_request(tmp_path: Path):
    corpus = tmp_path / "corpus"
    (corpus / "docs").mkdir(parents=True)
    filler = "".join(f"Filler line {i} of the limits page.\n" for i in range(60))
    # lines 63-64 already say what the edit writes over line 125
    text = "# Limits\n\n" + filler + "New limit.\nIt is 12.\n" + filler + "Old limit.\n"
    (corpus / "docs/limits.md").write_text(text)
    work = tmp_path / "work"
    work.mkdir()
    root = bench.copy_corpus(corpus, work, ["**/*.md"])
    files = bench.select(root, ("**/*.md",), (), False).files
    edit = {"id": "e", "path": "docs/limits.md", "old": "Old limit.", "new": "New limit.\nIt is 12."}
    edit |= {"question": "What is the limit?", "anchor": "New limit. It is 12.", "old_fact": "Old", "new_fact": "12"}
    assert bench.apply_edits(root, files, [edit], 0) == files  # level 0 scores `old`, which is unique
    with pytest.raises(SystemExit, match="first matches in docs/limits.md outside the text the edit puts there"):
        bench.apply_edits(root, files, [edit], 10)
    client = bench.BenchClient()
    with pytest.raises(SystemExit, match="outside the text the edit puts there"):
        bench.run_overlay(tmp_path / "w2", corpus, ["**/*.md"], [edit], tmp_path, client, "")
    assert client.calls == []


def test_an_anchor_that_first_matches_unchanged_text_on_the_edited_line_is_refused(tmp_path: Path):
    # `Python 3.13` already stands on the edited line, before the replaced text: a citation of it would resolve to
    # that unchanged aside, so a stale answer quoting the aside would count as quoting the edited fact
    corpus = tmp_path / "corpus"
    shutil.copytree(FIXTURE / "corpus", corpus)
    p = corpus / "docs/install.md"
    old = "Widget requires Python 3.12 or newer."
    p.write_text(p.read_text().replace(old, "Python 3.13 is not yet tested. " + old))
    edit = bench.load_jsonl(FIXTURE / "edits.jsonl")[0] | {"anchor": "Python 3.13"}
    client = bench.BenchClient()
    with pytest.raises(SystemExit, match="first matches in docs/install.md outside the text the edit puts there"):
        bench.run_overlay(tmp_path / "w", corpus, ["**/*.md"], [edit], tmp_path, client, "")
    assert client.calls == []
    # the control: the fixture's anchor, the whole edited requirement, first matches the replaced text
    rows = bench.run_overlay(
        tmp_path / "w2", corpus, ["**/*.md"], [edit | {"anchor": LINE}], tmp_path, ShortClient(), ""
    )
    assert all(r["states_fact"] and r["quotes_fact"] for r in rows)


def test_a_level_0_answer_with_an_overlay_measures_no_edited_level(tmp_path: Path):
    # the source corpus grew after the question run took the copy whose snapshot is the base: level 0 then answers
    # from that snapshot plus an overlay, and the edited levels are not measured against the base
    corpus, out, work = tmp_path / "src", tmp_path / "out", tmp_path / "work"
    shutil.copytree(FIXTURE / "corpus", corpus)
    out.mkdir()
    work.mkdir()
    client, edits = ShortClient(), bench.load_jsonl(FIXTURE / "edits.jsonl")[:1]
    questions = bench.load_jsonl(FIXTURE / "questions.jsonl")[:1]
    sys_ = bench.Systems(work, bench.copy_corpus(corpus, work, ["**/*.md"]), ["**/*.md"], client, None, "")
    rows = bench.run_questions(sys_, ["cag:gpt-6-luna"], questions, out, no_judge)
    with (corpus / "docs/faq.md").open("a") as f:
        f.write("".join(f"A new FAQ line {i} added upstream while the benchmark ran.\n" for i in range(40)))
    overlay = bench.run_overlay(work, corpus, ["**/*.md"], edits, out, client, "")
    assert overlay[0]["overlay_bytes"] and not any(r.get("overlay_measured") for r in overlay[1:])
    report = bench.write_report(out, corpus, rows, overlay, ["cag:gpt-6-luna"], True).read_text()
    assert "level 0 answered with an overlay" in report
    assert all(line.endswith("| 0/1 | n/a | n/a | n/a | n/a | n/a |") for line in level_rows(report, 5, 10, 25, 50))
    # the control: an unchanged source, level 0 answers from the base alone and every edited level is measured
    shutil.rmtree(corpus)
    shutil.copytree(FIXTURE / "corpus", corpus)
    overlay = bench.run_overlay(work, corpus, ["**/*.md"], edits, out, client, "")
    assert not overlay[0]["overlay_bytes"] and all(r["overlay_measured"] for r in overlay[1:])


def test_results_go_outside_the_corpus_and_hold_only_one_runs_artifacts(tmp_path: Path):
    corpus = tmp_path / "corpus"
    shutil.copytree(FIXTURE / "corpus", corpus)
    before = tree_hash(corpus)
    argv = ["--corpus", str(corpus), "--questions", str(FIXTURE / "questions.jsonl"), "--dry-run"]
    for inside in (corpus, corpus / "docs" / "results"):
        with pytest.raises(SystemExit, match="inside the corpus"):
            bench.main(argv + ["--out", str(inside)])
    assert tree_hash(corpus) == before
    out = tmp_path / "results"
    assert bench.main(argv + ["--edits", str(FIXTURE / "edits.jsonl"), "--out", str(out)]) == 0
    assert (out / "overlay.jsonl").is_file()
    (out / "accuracy.png").write_bytes(b"a chart of the earlier run")
    assert bench.main(argv + ["--out", str(out)]) == 0  # the same directory, without edits
    report = (out / "REPORT.md").read_text()
    assert not (out / "overlay.jsonl").exists() and "Overlay degradation" not in report
    png = out / "accuracy.png"
    assert ("accuracy.png" in report) == png.is_file()
    assert not png.is_file() or png.read_bytes() != b"a chart of the earlier run"


INSTALL_CITE = {"path": "docs/install.md", "quote": "Widget requires Python 3.12 or newer."}


@pytest.mark.parametrize("system", ["cag:gpt-6-luna", "full-nocache:gpt-6-luna"])
@pytest.mark.parametrize(
    ("body", "why"),
    [
        ({}, "no valid JSON"),
        ({"answer": "x", "answered": True, "citations": 42}, "does not match the schema"),
        ({"answer": "3.12", "citations": [INSTALL_CITE]}, "does not match the schema"),  # no `answered`
        ({"answer": "3.12", "answered": True}, "does not match the schema"),  # no `citations`
    ],
    ids=["empty", "wrong-shape", "no-answered", "no-citations"],
)
def test_a_billed_malformed_answer_keeps_its_usage_and_stays_out_of_latency(tmp_path: Path, system, body, why):
    sys_ = _systems(tmp_path)
    default, sent = sys_.client._answer, []

    def malformed_once(request, texts):  # the first request is billed as usual but its answer is unusable
        sent.append(request)
        return body if len(sent) == 1 else default(request, texts)

    sys_.client._answer = malformed_once

    def no_judge(args, cwd, prompt):
        raise bench.ClaudeError("no judge in this test")

    q = {"id": "q", "type": "direct", "question": "Which Python version does Widget require?"}
    q["expected"] = [{"path": INSTALL_CITE["path"], "anchor": INSTALL_CITE["quote"]}]
    first, second = bench.run_questions(sys_, [system], [q, q | {"id": "q2"}], tmp_path, no_judge)
    assert why in first["error"] and "error" not in second and len(sent) == 2
    assert not any(first[g][m] for g in ("original", "adjudicated") for m in ("file_hit", "line_overlap"))
    assert first["tokens_complete"] and first["cost_complete"] and first["cost_usd"] > 0
    assert sum(first["tokens"][k] for k in ("uncached", "cached", "written")) > 0
    (t,) = bench.summary([first, second], [system])
    for k in ("uncached", "cached", "written", "output"):
        assert t["tokens"][k] == first["tokens"][k] + second["tokens"][k]
    assert t["cost_usd"] == pytest.approx(first["cost_usd"] + second["cost_usd"], abs=1e-6)
    assert not t["cost_partial"] and not t["tokens_partial"] and t["median_seconds"] == second["seconds"]
    report = bench.write_report(tmp_path, tmp_path, [first, second], [], [system], True).read_text()
    assert f"| complete | {t['cost_usd']:.4f} |" in report and "known subtotal |" not in report


def test_an_answerability_only_correction_is_logged_and_counted_as_a_change(tmp_path: Path):
    files = {"docs/k8s.md": "Intro.\nWidget ships a Kubernetes operator.\n"}
    anchor = "Widget ships a Kubernetes operator."
    cite = {"path": "docs/k8s.md", "quote": anchor, "verified": True, "start": 2, "end": 2}
    answers = {"a": {"answer": "Yes.", "answered": True, "citations": [cite], "seconds": 1.0}}

    def claude(args, cwd, prompt):
        return bench._envelope({"correct": True, "reasoning": "the operator is documented"})

    # the golden set already names the source, but says the question is unanswered
    q = {"id": "q", "type": "unanswered", "question": "Kubernetes operator?"}
    q["expected"] = [{"path": "docs/k8s.md", "anchor": anchor}]
    (row,) = bench.run_questions(StubSystems(files, answers, tmp_path), ["a"], [q], tmp_path, claude)
    assert row["original"]["file_hit"] is False and row["original"]["line_overlap"] is False
    assert row["adjudicated"]["file_hit"] is True and row["adjudicated"]["line_overlap"] is True
    (rec,) = bench.load_jsonl(tmp_path / "adjudication.jsonl")
    assert rec["outcome"] == "changed" and rec["added"] == [] and rec["reasoning"] == "the operator is documented"
    report = bench.write_report(tmp_path, tmp_path, [row], [], ["a"], True).read_text()
    assert "1 accepted answers are logged with reasoning in adjudication.jsonl: 1 changed the golden set" in report


def test_input_files_at_artifact_paths_are_refused_before_cleanup(tmp_path: Path):
    out = tmp_path / "results"
    out.mkdir()
    edits, questions = out / "overlay.jsonl", out / "results.jsonl"
    shutil.copy(FIXTURE / "edits.jsonl", edits)
    shutil.copy(FIXTURE / "questions.jsonl", questions)
    base = ["--corpus", str(FIXTURE / "corpus"), "--dry-run", "--out", str(out)]
    with pytest.raises(SystemExit, match="--edits .* is a file this run writes"):
        bench.main(base + ["--questions", str(FIXTURE / "questions.jsonl"), "--edits", str(edits)])
    with pytest.raises(SystemExit, match="--questions .* is a file this run writes"):
        bench.main(base + ["--questions", str(out / "sub" / ".." / "results.jsonl")])
    assert edits.read_bytes() == (FIXTURE / "edits.jsonl").read_bytes()
    assert questions.read_bytes() == (FIXTURE / "questions.jsonl").read_bytes()
    assert sorted(p.name for p in out.iterdir()) == ["overlay.jsonl", "results.jsonl"]  # no system was asked


def no_judge(args, cwd, prompt):
    raise bench.ClaudeError("no judge in this test")


@pytest.mark.parametrize(
    "failure",
    [
        (0, json.dumps(ENVELOPE)),  # no structured_output
        (1, json.dumps(ENVELOPE | {"is_error": True, "subtype": "error_during_execution"})),
    ],
    ids=["no-structured-output", "error-envelope"],
)
def test_a_billed_failed_grep_reply_keeps_its_usage(tmp_path: Path, monkeypatch, failure):
    sys_ = _systems(tmp_path)
    billed = {"usage": {"input_tokens": 400, "output_tokens": 20}, "total_cost_usd": 0.002}
    answer = {"answer": "3.12", "answered": True, "citations": []}
    code, stdout = failure
    first = json.loads(stdout) | billed
    run = FakeRun((code, json.dumps(first), ""), (0, json.dumps(ENVELOPE | {"structured_output": answer}), ""))
    monkeypatch.setattr(bench.subprocess, "run", run)
    q = {"id": "q", "type": "direct", "question": "Which Python version does Widget require?", "expected": []}
    bad, good = bench.run_questions(sys_, ["grep:haiku"], [q, q | {"id": "q2"}], tmp_path, no_judge)
    assert "error" in bad and bad["tokens_complete"] and bad["cost_complete"] and bad["cost_usd"] == 0.002
    assert bad["tokens"] == {"uncached": 400, "cached": 0, "written": 0, "output": 20}
    (t,) = bench.summary([bad, good], ["grep:haiku"])
    assert t["tokens"]["uncached"] == 412 and t["cost_usd"] == pytest.approx(0.0143)
    assert not t["cost_partial"] and t["median_seconds"] == good["seconds"]


@pytest.mark.parametrize("system", ["cag:gpt-6-luna", "full-nocache:gpt-6-luna"])
def test_a_failed_response_without_usage_makes_the_cost_a_known_subtotal(tmp_path: Path, system: str):

    sys_ = _systems(tmp_path)
    healthy, sent = sys_.client.responses.create, []

    def no_usage_once(**request):
        sent.append(request)
        if len(sent) == 1:  # answered, so billed, but neither its usage nor its answer came back
            return SimpleNamespace(id="resp_x", output_text="", usage=None)
        return healthy(**request)

    sys_.client.responses = type("R", (), {"create": staticmethod(no_usage_once)})()
    q = {"id": "q", "type": "direct", "question": "Which Python version does Widget require?", "expected": []}
    bad, good = bench.run_questions(sys_, [system], [q, q | {"id": "q2"}], tmp_path, no_judge)
    assert "error" in bad and "tokens" not in bad and "cost_usd" not in bad
    assert bad["tokens_complete"] is False and bad["cost_complete"] is False
    (t,) = bench.summary([bad, good], [system])
    assert t["cost_partial"] and t["cost_usd"] == pytest.approx(good["cost_usd"], abs=1e-6)
    assert t["tokens"]["uncached"] == good["tokens"]["uncached"] and t["median_seconds"] == good["seconds"]
    report = bench.write_report(tmp_path, tmp_path, [bad, good], [], [system], True).read_text()
    assert t["tokens_partial"] and f"| known subtotal | {t['cost_usd']:.4f} (known subtotal) |" in report


def test_a_priced_failure_keeps_its_dollars_beside_a_reply_without_a_price(tmp_path: Path, monkeypatch):
    sys_ = _systems(tmp_path)
    answer = {"answer": "3.12", "answered": True, "citations": []}
    priced = ENVELOPE | {"usage": {"input_tokens": 400, "output_tokens": 20}, "total_cost_usd": 0.002}
    unpriced = ENVELOPE | {"structured_output": answer, "total_cost_usd": None}
    cost_only = ENVELOPE | {"is_error": True, "subtype": "error_during_execution", "total_cost_usd": 0.003}
    cost_only.pop("usage")
    run = FakeRun((0, json.dumps(priced), ""), (0, json.dumps(unpriced), ""), (1, json.dumps(cost_only), ""))
    monkeypatch.setattr(bench.subprocess, "run", run)
    q = {"id": "q", "type": "direct", "question": "Which Python version does Widget require?", "expected": []}
    qs = [q, q | {"id": "q2"}, q | {"id": "q3"}]
    bad, good, env = bench.run_questions(sys_, ["grep:haiku"], qs, tmp_path, no_judge)
    assert "error" in bad and bad["cost_usd"] == 0.002 and bad["tokens_complete"] and bad["cost_complete"]
    assert "cost_usd" not in good and good["tokens_complete"] and good["cost_complete"] is False
    assert "error" in env and env["cost_usd"] == 0.003 and env["cost_complete"] and "tokens" not in env
    assert env["tokens_complete"] is False
    (t,) = bench.summary([bad, good, env], ["grep:haiku"])
    assert t["cost_usd"] == pytest.approx(0.005) and t["cost_partial"]  # the unpriced reply's dollars are unknown
    assert t["tokens_partial"] and t["tokens"]["uncached"] == 400 + good["tokens"]["uncached"]
    assert t["median_seconds"] == good["seconds"]
    monkeypatch.undo()  # the report's own git call
    report = bench.write_report(tmp_path, tmp_path, [bad, good, env], [], ["grep:haiku"], True).read_text()
    assert "| known subtotal | 0.0050 (known subtotal) |" in report


def test_a_billed_overlay_failure_keeps_its_usage(tmp_path: Path):
    client = bench.BenchClient()
    default, sent = client._answer, []

    def empty_on_edited(request, texts):  # the first edited-level request is billed but answers nothing
        sent.append(request)
        return {} if len(sent) == 2 else default(request, texts)

    client._answer = empty_on_edited
    edits = bench.load_jsonl(FIXTURE / "edits.jsonl")[:1]
    rows = bench.run_overlay(tmp_path / "w", FIXTURE / "corpus", ["**/*.md"], edits, tmp_path, client, "")
    failed = rows[1]
    assert failed["level"] > 0 and "no valid JSON" in failed["error"] and failed["not_measured"] == "the request failed"
    assert failed["tokens_complete"] and failed["cost_complete"] and failed["cost_usd"] > 0
    assert failed["tokens"]["cached"] + failed["tokens"]["uncached"] > 0 and "seconds" not in failed


def test_an_anchor_outside_the_replacement_is_refused_before_any_request(tmp_path: Path):
    corpus = tmp_path / "corpus"
    (corpus / "docs").mkdir(parents=True)
    filler = "".join(f"Filler line {i} of the limits page.\n" for i in range(40))
    (corpus / "docs/limits.md").write_text("# Limits\n\nPolicy limit is 10. Legacy limit is 200.\n" + filler)
    edit = {"id": "e", "path": "docs/limits.md", "old": "Policy limit is 10.", "new": "Policy limit is 12."}
    edit |= {"question": "What is the policy limit?", "anchor": "Legacy limit is 200."}  # same line, untouched
    work = tmp_path / "work"
    work.mkdir()
    root = bench.copy_corpus(corpus, work, ["**/*.md"])
    files = bench.select(root, ("**/*.md",), (), False).files
    with pytest.raises(SystemExit, match="anchor `Legacy limit is 200.` is not part of its `new` text"):
        bench.apply_edits(root, files, [edit], 5)
    client = bench.BenchClient()
    with pytest.raises(SystemExit, match="is not part of its `new` text"):
        bench.run_overlay(tmp_path / "w2", corpus, ["**/*.md"], [edit], tmp_path, client, "")
    assert client.calls == []


@pytest.mark.parametrize(
    ("usage", "tokens", "complete"),
    [
        ("omitted", None, False),
        ({}, None, False),
        ({"input_tokens": 400}, {"uncached": 400}, False),  # partial: no output count
        (
            {"input_tokens": 0, "output_tokens": 0},  # explicit zeros are measured zeros
            {"uncached": 0, "cached": 0, "written": 0, "output": 0},
            True,
        ),
    ],
    ids=["omitted", "empty", "partial", "explicit-zero"],
)
def test_a_priced_claude_reply_records_only_the_token_counts_it_reported(
    tmp_path: Path, monkeypatch, usage, tokens, complete
):
    sys_ = _systems(tmp_path)
    answer = {"answer": "3.12", "answered": True, "citations": []}
    reply = ENVELOPE | {"structured_output": answer, "total_cost_usd": 0.002, "usage": usage}
    if usage == "omitted":
        reply.pop("usage")
    monkeypatch.setattr(bench.subprocess, "run", FakeRun((0, json.dumps(reply), "")))
    q = {"id": "q", "type": "direct", "question": "Which Python version does Widget require?", "expected": []}
    (row,) = bench.run_questions(sys_, ["grep:haiku"], [q], tmp_path, no_judge)
    assert "error" not in row and row["cost_usd"] == 0.002 and row["cost_complete"]
    assert row.get("tokens") == tokens and row["tokens_complete"] is complete
    (t,) = bench.summary([row], ["grep:haiku"])
    assert t["tokens_partial"] is not complete and t["cost_usd"] == 0.002 and not t["cost_partial"]
    monkeypatch.undo()  # the report's own git call
    report = bench.write_report(tmp_path, tmp_path, [row], [], ["grep:haiku"], True).read_text()
    assert ("| known subtotal | 0.0020 |" in report) is not complete
    assert ("| complete | 0.0020 |" in report) is complete


@pytest.mark.parametrize(("statuses", "complete"), [((500, 400), False), ((400,), True)], ids=["500-then-400", "400"])
def test_a_live_benchmark_request_is_one_transport_attempt(tmp_path: Path, monkeypatch, statuses, complete):
    import httpx2 as httpx

    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        status = statuses[min(len(sent), len(statuses)) - 1]
        return httpx.Response(status, json={"error": {"message": f"status {status}", "type": "x"}})

    real = bench.provider.openai.OpenAI
    monkeypatch.setattr(
        bench.provider.openai,
        "OpenAI",
        lambda **kw: real(**kw, http_client=httpx.Client(transport=httpx.MockTransport(handler))),
    )
    client = bench.live_client("sk-test", "http://127.0.0.1:9/v1")
    work = tmp_path / "w"
    work.mkdir()
    root = bench.copy_corpus(FIXTURE / "corpus", work, ["**/*.md"])
    sys_ = bench.Systems(work, root, ["**/*.md"], client, None, "sk-test")
    q = {"id": "q", "type": "direct", "question": "Which Python version does Widget require?", "expected": []}
    (row,) = bench.run_questions(sys_, ["full-nocache"], [q], tmp_path, no_judge)
    # one attempt: a 500 may have been billed with unknown usage, so the row's billing is not complete; a refused
    # 400 is unbilled, so it is
    assert len(sent) == 1 and "error" in row
    assert row["tokens_complete"] is complete and row["cost_complete"] is complete


ASIDE_EDIT = {"new": "Widget requires Python 3.13 or newer. See the index."}
LONGER_EDIT = {"new": "Widget requires Python 3.13 or newer. Python 3.130 is not supported."}
LINE = "Widget requires Python 3.13 or newer."
# an aside naming a longer value beside the edit, and the edit's accepted form with its final period
AVOID_EDIT = {"new": "Widget requires Python 3.13 or newer. Avoid Python 3.130.", "new_answers": ["Python 3.13."]}


class ShortClient(bench.BenchClient):
    """The fixture's client answering as the edits' questions ask: with just the fact its quoted line states."""

    def _answer(self, request, texts):
        out = super()._answer(request, texts)
        facts = [
            f
            for e in bench.load_jsonl(FIXTURE / "edits.jsonl")
            for f in (e["old_fact"], e["new_fact"])
            if out["citations"] and bench.has_fact(out["citations"][0]["quote"], f)
        ]
        return out | {"answer": facts[0]} if facts else out


@pytest.mark.parametrize(
    ("edit", "answer", "quote", "states", "quotes"),
    [
        ({}, "3.12", "Widget requires Python", False, False),  # the start of the line, which both versions share
        (ASIDE_EDIT, "3.12", "See the index.", False, False),  # an aside the edit added beside the changed fact
        ({}, "Widget requires Python 3.12.", LINE, False, True),  # the edited fact itself, beside a stale answer
        ({}, "Widget requires Python 3.130 or newer", LINE, False, True),  # a longer value than the fact
        ({}, "Python 3.13 is optional. Widget requires Python 3.11", LINE, False, True),  # the fact named, rejected
        (LONGER_EDIT, "3.13", "Python 3.130 is not supported.", True, False),  # a quote of a longer value
        # a quote that ends inside 3.130 in the file: it verifies, but its 3.13 is not a whole value there
        (AVOID_EDIT, "Python 3.13.", "Avoid Python 3.13", True, False),
        (AVOID_EDIT, "Python 3.13.", LINE, True, True),  # the control: the whole 3.13 of the anchor
    ],
    ids=[
        "shared-start",
        "added-aside",
        "stale-answer-correct-quote",
        "longer-value",
        "named-and-rejected",
        "longer-quote",
        "quote-inside-a-longer-value",
        "accepted-form-whole-quote",
    ],
)
def test_overlay_accuracy_scores_the_fact_the_question_asks_about(
    tmp_path: Path, edit: dict, answer: str, quote: str, states: bool, quotes: bool
):
    # The genuine 3.12 to 3.13 edit (with text appended in two cases); the model gives `answer` and quotes `quote`.
    # Every quote verifies and overlaps the edited line, so file hit, lines overlap and verified citations are 100%;
    # only the short answer 3.13 states the fact, and only a quote of 3.13 as a whole value shows it.
    edits = [bench.load_jsonl(FIXTURE / "edits.jsonl")[0] | edit]
    given = {"answer": answer, "answered": True, "citations": [{"path": "docs/install.md", "quote": quote}]}
    rows = bench.run_overlay(
        tmp_path / "w", FIXTURE / "corpus", ["**/*.md"], edits, tmp_path, bench.BenchClient(answer=lambda r: given), ""
    )
    later = [r for r in rows if r["level"]]
    assert all(r["overlay_measured"] and r["line_overlap"] and r["verified_ratio"] == 1.0 for r in later)
    assert all(r["states_fact"] is states and r["quotes_fact"] is quotes for r in later)
    report = bench.write_report(tmp_path, FIXTURE / "corpus", [], rows, ["cag:gpt-6-luna"], True).read_text()
    pct = {True: "100%", False: "0%"}
    end = f"| 1/1 | 100% | 100% | 100% | {pct[states]} | {pct[quotes]} |"
    assert all(line.endswith(end) for line in level_rows(report, 5, 10, 25, 50))
    # the control: the short answer 3.13 quoting the edited line (3.12 and its line at level 0)
    rows = bench.run_overlay(tmp_path / "w2", FIXTURE / "corpus", ["**/*.md"], edits, tmp_path, ShortClient(), "")
    assert all(r["states_fact"] and r["quotes_fact"] for r in rows)
    assert [r["answer"] for r in rows] == ["3.12"] + ["3.13"] * 4
    report = bench.write_report(tmp_path, FIXTURE / "corpus", [], rows, ["cag:gpt-6-luna"], True).read_text()
    assert all(
        line.endswith("| 1/1 | 100% | 100% | 100% | 100% | 100% |") for line in level_rows(report, 5, 10, 25, 50)
    )
    assert level_rows(report, 0)[0].endswith("| base | 100% | 100% | 100% | 100% | 100% |")
    # an accepted form of the fact counts as well; a form that does not state its own fact is refused before asking
    assert bench.states_fact({"answered": True, "answer": "Python 3.13."}, ["3.13", "Python 3.13"])
    client = bench.BenchClient()
    with pytest.raises(SystemExit, match="its `new_answers` must be a list of short answers"):
        bench.run_overlay(
            tmp_path / "w3",
            FIXTURE / "corpus",
            ["**/*.md"],
            [edits[0] | {"new_answers": ["3.130"]}],
            tmp_path,
            client,
            "",
        )
    assert client.calls == []


@pytest.mark.parametrize(
    ("new", "quote", "overlap", "quotes"),
    [
        # `Python 3.13` first matches inside the aside's 3.130, a line before the edited fact: the verifier resolves it
        # there, so it neither overlaps the expected line nor quotes the fact, though a later match is the fact
        ("Avoid Python 3.130.\nWidget requires Python 3.13 or newer.", "Python 3.13", False, False),
        ("Avoid Python 3.130. Widget requires Python 3.13 or newer.", "Python 3.13", True, False),  # one line
        ("Avoid Python 3.130.\nWidget requires Python 3.13 or newer.", LINE, True, True),  # the controls: the whole
        ("Avoid Python 3.130. Widget requires Python 3.13 or newer.", LINE, True, True),  # requirement quoted
    ],
    ids=["aside-line-before", "aside-same-line", "aside-line-before-whole-quote", "aside-same-line-whole-quote"],
)
def test_overlay_quotes_the_fact_only_where_the_verifier_resolved_the_quote(
    tmp_path: Path, new: str, quote: str, overlap: bool, quotes: bool
):
    edits = [bench.load_jsonl(FIXTURE / "edits.jsonl")[0] | {"new": new}]
    given = {"answer": "3.13", "answered": True, "citations": [{"path": "docs/install.md", "quote": quote}]}
    rows = bench.run_overlay(
        tmp_path / "w", FIXTURE / "corpus", ["**/*.md"], edits, tmp_path, bench.BenchClient(answer=lambda r: given), ""
    )
    later = [r for r in rows if r["level"]]
    assert all(r["overlay_measured"] and r["verified_ratio"] == 1.0 and r["states_fact"] for r in later)
    assert all(r["line_overlap"] is overlap and r["quotes_fact"] is quotes for r in later)
    report = bench.write_report(tmp_path, FIXTURE / "corpus", [], rows, ["cag:gpt-6-luna"], True).read_text()
    pct = {True: "100%", False: "0%"}
    end = f"| 1/1 | 100% | {pct[overlap]} | 100% | 100% | {pct[quotes]} |"
    assert all(line.endswith(end) for line in level_rows(report, 5, 10, 25, 50))


def schema_client(short: int, counted: int = 120) -> bench.BenchClient:
    """The fixture's client with a 120-token answer schema rendered before the cache breakpoint, as the provider
    documents: the count of a request that carries `text` adds `counted` tokens for it, and every cache write and read
    covers it, less `short` prefix tokens left as uncached input. Every count request is kept in `counted`."""
    client = ShortClient()
    create, count, client.counted = client._create, client._count, []
    kept = client.counted

    def counting(**req):
        kept.append(req)
        return SimpleNamespace(input_tokens=count(**req).input_tokens + (counted if "text" in req else 0))

    def created(**req):
        out = create(**req)
        u = out.usage
        d, more = u.input_tokens_details, 120 - short
        u.input_tokens += 120
        if d.cached_tokens:
            d.cached_tokens += more
        elif d.cache_write_tokens:
            w = d.cache_write_tokens_details
            d.cache_write_tokens += more
            w.ttl_12h_tokens += more if w.ttl_12h_tokens else 0
            w.ttl_30m_tokens += more if w.ttl_30m_tokens else 0
        return out

    client.responses.create, client.responses.input_tokens.count = created, counting
    return client


def test_the_overlay_base_is_counted_on_the_request_level_0_sent(tmp_path: Path):
    # The schema puts 120 tokens before the breakpoint: the base is 2,132 tokens, and every write and read covers
    # 2,032 of them. A count of the developer message alone (2,012) would pass that for the whole base.
    edits = bench.load_jsonl(FIXTURE / "edits.jsonl")
    client = schema_client(100)
    rows = bench.run_overlay(tmp_path / "w", FIXTURE / "corpus", ["**/*.md"], edits, tmp_path, client, "")
    level0 = [r for r in rows if r["level"] == 0]
    assert [r["base_tokens"] for r in level0] == [2_132, 2_132]
    assert all(r["tokens"]["cached"] + r["tokens"]["written"] == 2_032 for r in level0)
    # each count request is a sent level-0 request cut after its breakpoint, its schema and reasoning kept
    assert len(client.counted) == 2
    for counted in client.counted:
        sent = next(c for c in client.calls if c["input"][:1] == counted["input"] and len(c["input"]) == 2)
        assert counted["text"] == sent["text"] and counted.get("reasoning") == sent.get("reasoning")
        assert counted["model"] == sent["model"] and len(counted["input"]) == 1
    later = [r for r in rows if r["level"]]
    assert all(r["tokens"]["cached"] == 2_032 and r["not_measured"] == "no cached level-0 base" for r in later)
    report = bench.write_report(tmp_path, FIXTURE / "corpus", [], rows, ["cag:gpt-6-luna"], True).read_text()
    assert "could not measure cached overlays" in report
    assert all(line.endswith("| 0/2 | n/a | n/a | n/a | n/a | n/a |") for line in level_rows(report, 5, 10, 25, 50))
    # the control: the same settings, every write and read covering the whole 2,132-token base
    rows = bench.run_overlay(tmp_path / "w2", FIXTURE / "corpus", ["**/*.md"], edits, tmp_path, schema_client(0), "")
    assert bench.check_overlay(rows) == [] and all(r["overlay_measured"] for r in rows if r["level"])
    report = bench.write_report(tmp_path, FIXTURE / "corpus", [], rows, ["cag:gpt-6-luna"], True).read_text()
    assert all(
        line.endswith("| 2/2 | 100% | 100% | 100% | 100% | 100% |") for line in level_rows(report, 5, 10, 25, 50)
    )


def test_the_count_request_is_the_request_cut_after_its_last_breakpoint():
    sent = []
    client = SimpleNamespace(
        responses=SimpleNamespace(
            input_tokens=SimpleNamespace(count=lambda **kw: sent.append(kw) or SimpleNamespace(input_tokens=7))
        )
    )
    req = bench.provider.build_request(
        model="gpt-6-luna", prefix=["a" * 40, "b" * 40], tail=["overlay", "question"], ttl="12h", effort="none"
    )
    assert bench.provider.prefix_tokens(client, req) == 7
    (kw,) = sent
    assert kw["input"] == req["input"][:1] and kw["text"] == req["text"] and kw["reasoning"] == {"effort": "none"}
    assert set(kw) == {"model", "input", "text", "reasoning"}
    # no breakpoint: nothing to count
    plain = bench.provider.build_request(
        model="gpt-6-luna", prefix="a", tail=["q"], ttl="12h", effort=None, cache=False
    )
    assert bench.provider.prefix_tokens(client, plain) is None and len(sent) == 1


def test_usage_above_the_count_of_the_base_measures_no_overlay(tmp_path: Path):
    # The base is 2,132 tokens and every write and read covers 2,032 of them, but the provider counts only 1,932 up to
    # the breakpoint: the count is at least the size of the base, so usage above it contradicts it and decides nothing.
    edits = bench.load_jsonl(FIXTURE / "edits.jsonl")
    rows = bench.run_overlay(
        tmp_path / "w", FIXTURE / "corpus", ["**/*.md"], edits, tmp_path, schema_client(100, -80), ""
    )
    assert all(r["base_tokens"] == 1_932 for r in rows if r["level"] == 0)
    later = [r for r in rows if r["level"]]
    assert all(r["tokens"]["cached"] == 2_032 and r["not_measured"] == "no cached level-0 base" for r in later)
    (problem,) = bench.check_overlay(rows)
    assert "the usage contradicts the count" in problem
    report = bench.write_report(tmp_path, FIXTURE / "corpus", [], rows, ["cag:gpt-6-luna"], True).read_text()
    assert all(line.endswith("| 0/2 | n/a | n/a | n/a | n/a | n/a |") for line in level_rows(report, 5, 10, 25, 50))
    # a later row that read more than the base's count is not measured either
    tokens = {"uncached": 10, "cached": 2_000, "written": 0, "output": 5}
    ok = {"snapshot": "s1", "overlay_bytes": 40, "tokens": tokens}
    rows = [{"level": 0, "base_tokens": 2_000} | ok | {"overlay_bytes": 0}, {"level": 5} | ok]
    rows.append({"level": 5} | ok | {"tokens": tokens | {"cached": 2_100}})
    assert bench.check_overlay(rows) == [] and [r["overlay_measured"] for r in rows[1:]] == [True, False]
    assert "more than the 2,000 the provider counts" in rows[2]["not_measured"]
    # a level-0 row whose own count failed is checked against the other's count of the same base
    for seen, contradicts in ((2_100, True), (2_000, False)):
        rows = [{"level": 0, "base_tokens": 2_000} | ok | {"overlay_bytes": 0}, {"level": 5} | ok]
        rows.insert(1, {"level": 0} | ok | {"overlay_bytes": 0, "tokens": tokens | {"cached": seen}})
        problems = bench.check_overlay(rows)
        assert bool(problems) is contradicts and rows[2]["overlay_measured"] is not contradicts
        assert contradicts is False or "the usage contradicts the count" in problems[0]


def test_an_edited_read_that_also_wrote_past_the_count_of_the_base_is_not_measured(tmp_path: Path):
    # The base is 2,132 tokens and the provider counts 2,132: level 0 wrote and read exactly that. Every edited request
    # read the whole 2,132 and wrote one more token, 2,133 in all: its one breakpoint closes the base, so that usage
    # contradicts the count and measures nothing.
    edits = bench.load_jsonl(FIXTURE / "edits.jsonl")

    def over(client: bench.BenchClient) -> bench.BenchClient:
        create = client.responses.create

        def created(**req):
            out = create(**req)
            d = out.usage.input_tokens_details
            if len(req["input"]) > 2 and d.cached_tokens:  # an edited request: base, overlay, question
                d.cache_write_tokens = (d.cache_write_tokens or 0) + 1
                d.cache_write_tokens_details.ttl_12h_tokens = (d.cache_write_tokens_details.ttl_12h_tokens or 0) + 1
                out.usage.input_tokens += 1
            return out

        client.responses.create = created
        return client

    client = over(schema_client(0))
    rows = bench.run_overlay(tmp_path / "w", FIXTURE / "corpus", ["**/*.md"], edits, tmp_path, client, "")
    assert bench.check_overlay(rows) == []
    later = [r for r in rows if r["level"]]
    assert all(r["tokens"]["cached"] == 2_132 and r["tokens"]["written"] == 1 for r in later)
    assert all("2,133 in all, more than the 2,132" in r["not_measured"] for r in later)
    report = bench.write_report(tmp_path, FIXTURE / "corpus", [], rows, ["cag:gpt-6-luna"], True).read_text()
    assert all(line.endswith("| 0/2 | n/a | n/a | n/a | n/a | n/a |") for line in level_rows(report, 5, 10, 25, 50))
    assert "exactly the tokens the provider counts" in report and "at least the tokens" not in report
    # the control: the same exact whole reads with no write beside them
    rows = bench.run_overlay(tmp_path / "w2", FIXTURE / "corpus", ["**/*.md"], edits, tmp_path, schema_client(0), "")
    assert all(r["overlay_measured"] for r in rows if r["level"])
