"""Benchmark harness: cag-mcp against the alternatives on a real corpus (PRD section 12).

    uv run --group charts benchmarks/run.py --corpus ~/proj/work/loop-manager --questions questions.jsonl
    uv run benchmarks/run.py --corpus DIR --questions FILE --dry-run      # fake clients, no network, no key

Questions file, one JSON object per line:
    {"id": "q1", "type": "direct|paraphrased|multi|unanswered", "question": "...",
     "expected": [{"path": "docs/a.md", "anchor": "a verbatim line or phrase of that file"}]}
Edits file for the overlay degradation run (--edits), one JSON object per line:
    {"id": "e1", "path": "docs/a.md", "old": "text in the file", "new": "replacement",
     "question": "a question about the changed fact", "anchor": "verbatim text of the new fact"}

The corpus is never modified in place: every system works on a temporary copy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cag_mcp import citations, provider, reporting
from cag_mcp.corpus import render_prefix, select
from cag_mcp.engine import Engine
from cag_mcp.fake import FakeClient

HERE = Path(__file__).resolve().parent
ANSWER_MODELS = ("gpt-6-luna", "gpt-6.1-terra")
CLAUDE_MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}
JUDGE_MODEL = "claude-opus-5-5"
EMBEDDING_MODEL = "text-embedding-3-small"
SYSTEMS = (
    [f"cag:{m}" for m in ANSWER_MODELS]
    + ["naive-vector:gpt-6-luna", "full-nocache:gpt-6-luna"]
    + [f"grep:{k}" for k in CLAUDE_MODELS]
)
LABELS = {"naive-vector:gpt-6-luna": "naive vector baseline (gpt-6-luna)"}
OVERLAY_LEVELS = (0, 5, 10, 25, 50)
QUESTION_TYPES = ("direct", "paraphrased", "multi", "unanswered")
CITE_PROMPT = (
    "Answer the question from the documentation in the current directory, briefly. Reply with only a JSON object: "
    '{"answer": str, "answered": bool, "citations": [{"path": str, "quote": str}]} where path is relative to the '
    "current directory and quote is a short verbatim excerpt of that file. Set answered to false when the "
    "documentation does not answer the question.\n\nQuestion: "
)
ClaudeRunner = Callable[[list[str], Path], dict[str, Any]]


# --- inputs ------------------------------------------------------------------------------------------------------


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate_questions(questions: list[dict[str, Any]]) -> None:
    for q in questions:
        missing = {"id", "type", "question", "expected"} - q.keys()
        if missing:
            raise SystemExit(f"question {q.get('id', '?')}: missing {sorted(missing)}")
        if q["type"] not in QUESTION_TYPES:
            raise SystemExit(f"question {q['id']}: type must be one of {QUESTION_TYPES}")


def copy_corpus(corpus: Path, into: Path) -> Path:
    target = into / "corpus"
    shutil.copytree(corpus, target, ignore=shutil.ignore_patterns(".git"), symlinks=True)
    return target


def expected_ranges(q: dict[str, Any], files: dict[str, str]) -> list[tuple[str, int | None, int | None]]:
    out = []
    for e in q["expected"]:
        found = citations.locate(files.get(e["path"], ""), e.get("anchor", "")) if e.get("anchor") else None
        out.append((e["path"], *(found or (None, None))))
    return out


# --- scoring -----------------------------------------------------------------------------------------------------


def score(q: dict[str, Any], result: dict[str, Any], expected: list[tuple[str, int | None, int | None]]) -> dict:
    cited = [c for c in result.get("citations", []) if c.get("verified")]
    if q["type"] == "unanswered" or not expected:
        correct = not result.get("answered", True)
        return {"file_hit": correct, "line_overlap": correct, "verified_ratio": _ratio(result)}
    file_hit = any(c["path"] == p for c in cited for p, _, _ in expected)
    overlap = any(
        c["path"] == p and s is not None and c["start"] <= e and s <= c["end"] for c in cited for p, s, e in expected
    )
    return {"file_hit": file_hit, "line_overlap": overlap, "verified_ratio": _ratio(result)}


def _ratio(result: dict[str, Any]) -> float | None:
    cs = result.get("citations", [])
    return sum(1 for c in cs if c.get("verified")) / len(cs) if cs else None


# --- systems -----------------------------------------------------------------------------------------------------


class BenchClient(FakeClient):
    """The fake OpenAI client plus deterministic bag-of-words embeddings, for --dry-run and tests."""

    def __init__(self, **kw: Any):
        super().__init__(**kw)
        self.embeddings = type("E", (), {"create": staticmethod(self._embed)})()

    @staticmethod
    def _embed(model: str, input: list[str]) -> Any:
        def vec(text: str) -> list[float]:
            v = [0.0] * 64
            for w in re.findall(r"[a-z0-9]{4,}", text.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
            return v

        data = [type("D", (), {"embedding": vec(t)})() for t in input]
        usage = type("U", (), {"prompt_tokens": sum(len(t) // 4 for t in input), "total_tokens": 0})()
        return type("R", (), {"data": data, "usage": usage})()


def _usage_dict(u: provider.Usage) -> dict[str, int]:
    return {"uncached": u.uncached, "cached": u.cached, "written": u.written, "output": u.output}


class Systems:
    def __init__(self, workdir: Path, corpus: Path, include: list[str], client: Any, claude: ClaudeRunner, key: str):
        self.workdir, self.corpus, self.include = workdir, corpus, include
        self.client, self.claude, self.key = client, claude, key
        self.files = select(corpus, tuple(include), (), respect_gitignore=False).files
        self._engines: dict[str, Engine] = {}
        self._chunks: list[dict[str, Any]] | None = None

    def engine(self, model: str, root: Path | None = None, extra_toml: str = "") -> Engine:
        key = f"{model}:{root}"
        if key not in self._engines:
            root = root or self.corpus
            (root / ".cag-mcp.toml").write_text(
                extra_toml + f"[corpus.default]\ninclude = {json.dumps(self.include)}\n"
            )
            env = {
                "HOME": str(self.workdir),
                "XDG_CONFIG_HOME": str(self.workdir / "config"),
                "CAG_MCP_STATE_DIR": str(self.workdir / "state"),
                "CAG_MCP_MODEL": model,
                "CAG_MCP_RESPECT_GITIGNORE": "false",
            }
            self._engines[key] = Engine(root, env=env, client_factory=lambda s: self.client)
        return self._engines[key]

    def ask(self, system: str, question: str) -> dict[str, Any]:
        kind, _, model = system.partition(":")
        started = time.monotonic()
        result = getattr(self, "_" + kind.replace("-", "_"))(model, question)
        return result | {"seconds": round(time.monotonic() - started, 3)}

    def _cag(self, model: str, question: str) -> dict[str, Any]:
        r = self.engine(model).answer(question)
        return {
            "answer": r["answer"],
            "answered": r["answered"],
            "citations": r["citations"],
            "tokens": _usage_dict(r["usage"]),
            "cost_usd": r["cost_usd"],
        }

    def _answer_with(self, model: str, prefix: str, question: str, extra: dict[str, int] | None = None) -> dict:
        request = provider.build_request(
            model=model,
            prefix=prefix,
            tail=[f"Question: {question}"],
            ttl="30m",
            effort=provider.reasoning_effort(model, None),
            cache=False,
        )
        response = provider.create(self.client, request, self.key)
        answer, usage = provider.parse_answer(response), provider.usage_of(response)
        return {
            "answer": answer["answer"],
            "answered": answer["answered"],
            "citations": citations.resolve(answer["citations"], self.files),
            "tokens": _usage_dict(usage) | (extra or {}),
            "cost_usd": provider.cost_usd(usage, provider.prices_for(model), "30m"),
        }

    def _full_nocache(self, model: str, question: str) -> dict[str, Any]:
        return self._answer_with(model, render_prefix(self.files)[0].decode(), question)

    def _naive_vector(self, model: str, question: str, k: int = 8, lines_per_chunk: int = 40) -> dict[str, Any]:
        """Deliberately naive: fixed-size line chunks, one embedding each, brute-force cosine, top-k."""
        embed_tokens = 0
        if self._chunks is None:
            self._chunks = []
            for path, text in self.files.items():
                lines = text.splitlines()
                for i in range(0, max(len(lines), 1), lines_per_chunk):
                    self._chunks.append({"path": path, "text": "\n".join(lines[i : i + lines_per_chunk])})
            for i in range(0, len(self._chunks), 256):
                batch = self._chunks[i : i + 256]
                r = self.client.embeddings.create(model=EMBEDDING_MODEL, input=[c["text"] or " " for c in batch])
                embed_tokens += r.usage.prompt_tokens
                for c, d in zip(batch, r.data, strict=True):
                    c["vec"] = d.embedding
        r = self.client.embeddings.create(model=EMBEDDING_MODEL, input=[question])
        embed_tokens += r.usage.prompt_tokens
        qv = r.data[0].embedding
        top = sorted(self._chunks, key=lambda c: -_cosine(qv, c["vec"]))[:k]
        prefix = "Excerpts of the documentation follow; cite the file paths given.\n" + "".join(
            f'<file path="{c["path"]}">\n{c["text"]}\n</file>\n' for c in top
        )
        result = self._answer_with(model, prefix, question, {"embedding": embed_tokens})
        return result | {"cost_note": "embedding tokens not priced"}

    def _grep(self, which: str, question: str) -> dict[str, Any]:
        args = [
            "claude",
            "-p",
            "--model",
            CLAUDE_MODELS[which],
            "--allowedTools",
            "Read,Grep,Glob",
            "--output-format",
            "json",
            CITE_PROMPT + question,
        ]
        out = self.claude(args, self.corpus)
        answer = _json_in(out.get("result", ""))
        usage = out.get("usage", {})
        return {
            "answer": answer.get("answer", ""),
            "answered": bool(answer.get("answered", True)),
            "citations": citations.resolve(
                [
                    {"path": str(c.get("path", "")), "quote": str(c.get("quote", ""))}
                    for c in answer.get("citations", [])
                ],
                self.files,
            ),
            "tokens": {
                "uncached": usage.get("input_tokens", 0),
                "cached": usage.get("cache_read_input_tokens", 0),
                "written": usage.get("cache_creation_input_tokens", 0),
                "output": usage.get("output_tokens", 0),
            },
            "cost_usd": out.get("total_cost_usd"),
        }


def _cosine(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb) if na and nb else 0.0


def _json_in(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except ValueError:
        data = {}
    return data if isinstance(data, dict) else {}


def real_claude(args: list[str], cwd: Path) -> dict[str, Any]:
    out = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=900, check=False)
    if out.returncode != 0:
        return {"result": "", "error": out.stderr[-500:]}
    return _json_in(out.stdout)


def fake_claude(args: list[str], cwd: Path) -> dict[str, Any]:
    """A stand-in for `claude -p`: a grep agent picks the line sharing most words; the judge accepts verified quotes."""
    prompt = args[-1]
    if prompt.startswith("JUDGE"):
        verdict = '"verified": true' in prompt
        return {"result": json.dumps({"correct": verdict, "reasoning": "fake judge: trusts verified citations"})}
    question = prompt.rsplit("Question: ", 1)[-1]
    words = {w.lower() for w in re.findall(r"[A-Za-z0-9_]{4,}", question)}
    best, best_score = None, 0
    for path in sorted(cwd.rglob("*.md")):
        for line in path.read_text().splitlines():
            s = len(words & {w.lower() for w in re.findall(r"[A-Za-z0-9_]{4,}", line)})
            if s > best_score:
                best, best_score = (path.relative_to(cwd).as_posix(), line.strip()), s
    body = (
        {"answer": best[1], "answered": True, "citations": [{"path": best[0], "quote": best[1]}]}
        if best
        else {"answer": "Not in the docs.", "answered": False, "citations": []}
    )
    return {"result": json.dumps(body), "usage": {"input_tokens": 100, "output_tokens": 20}, "total_cost_usd": None}


# --- adjudication ------------------------------------------------------------------------------------------------


def judge(claude: ClaudeRunner, corpus: Path, files: dict[str, str], q: dict[str, Any], result: dict) -> dict:
    """A judge reads the cited lines and decides whether the answer is right despite the golden set."""
    cited = []
    for c in result.get("citations", []):
        lines = files.get(c["path"], "").splitlines()
        text = "\n".join(lines[c["start"] - 1 : c["end"]]) if c.get("verified") else "(quote not found)"
        cited.append({"path": c["path"], "verified": bool(c.get("verified")), "lines": text})
    prompt = (
        "JUDGE. A benchmark question, the expected sources, a system's answer and the lines it cited follow. "
        "Read the cited lines (and the files in the current directory if needed) and decide whether the answer is "
        'right. Reply with only JSON: {"correct": bool, "reasoning": str}.\n\n'
        + json.dumps(
            {"question": q, "answer": result.get("answer"), "answered": result.get("answered"), "cited": cited}
        )
    )
    out = claude(["claude", "-p", "--model", JUDGE_MODEL, "--allowedTools", "Read,Grep,Glob", prompt], corpus)
    verdict = _json_in(out.get("result", ""))
    return {"correct": bool(verdict.get("correct")), "reasoning": str(verdict.get("reasoning", ""))}


# --- the runs ----------------------------------------------------------------------------------------------------


def run_questions(sys_: Systems, systems: list[str], questions: list[dict], out: Path, claude: ClaudeRunner) -> list:
    rows = []
    adjudicated = {q["id"]: list(q["expected"]) for q in questions}
    with (out / "results.jsonl").open("w") as rf, (out / "adjudication.jsonl").open("w") as af:
        for system in systems:
            for q in questions:
                try:
                    result = sys_.ask(system, q["question"])
                except Exception as e:  # one failing system or question must not end the run
                    result = {"error": provider.redact(str(e), sys_.key), "citations": [], "answered": True}
                exp = expected_ranges(q, sys_.files)
                row = {"system": system, "label": LABELS.get(system, system), "question": q["id"], "type": q["type"]}
                row |= result | {"original": score(q, result, exp)}
                if not row["original"]["line_overlap"] and "error" not in result:
                    verdict = judge(claude, sys_.corpus, sys_.files, q, result)
                    row["judge"] = verdict
                    added = [
                        {"path": c["path"], "anchor": c["quote"]}
                        for c in result["citations"]
                        if verdict["correct"] and c.get("verified")
                    ]
                    added = [e for e in added if e not in adjudicated[q["id"]]]
                    if added or (verdict["correct"] and q["type"] == "unanswered"):
                        if q["type"] != "unanswered":
                            adjudicated[q["id"]] += added
                        correction = {"question": q["id"], "system": system, "added": added}
                        if q["type"] == "unanswered":
                            correction["note"] = "the golden set says unanswered; the judge accepted the answer"
                        af.write(json.dumps(correction | {"reasoning": verdict["reasoning"]}) + "\n")
                rows.append(row)
                rf.write(json.dumps(row) + "\n")
    for row in rows:  # second scoring, against the adjudicated golden set
        q = next(q for q in questions if q["id"] == row["question"])
        adj = q | {"expected": adjudicated[q["id"]]}
        if row["type"] == "unanswered" and row.get("judge", {}).get("correct"):
            row["adjudicated"] = {
                "file_hit": True,
                "line_overlap": True,
                "verified_ratio": row["original"]["verified_ratio"],
            }
        else:
            row["adjudicated"] = score(adj, row, expected_ranges(adj, sys_.files))
    return rows


def apply_edits(root: Path, edits: list[dict], level: int, total_bytes: int) -> int:
    """Apply the fact edits, then pad with line rewrites until about `level`% of the corpus volume changed."""
    changed = 0
    if level == 0:
        return 0
    for e in edits:
        path = root / e["path"]
        text = path.read_text()
        if e["old"] not in text:
            raise SystemExit(f"edit {e['id']}: `old` text not found in {e['path']}")
        path.write_text(text.replace(e["old"], e["new"], 1))
        changed += len(e["new"].encode())
    edited = {e["path"] for e in edits}
    for path in sorted(p for p in root.rglob("*.md") if p.relative_to(root).as_posix() not in edited):
        if changed >= total_bytes * level / 100:
            break
        lines = path.read_text().splitlines(keepends=True)
        for i, line in enumerate(lines):
            if changed >= total_bytes * level / 100:
                break
            if line.strip():
                lines[i] = line.rstrip("\n") + " (revised)\n"
                changed += len(lines[i].encode())
        path.write_text("".join(lines))
    return changed


def run_overlay(
    corpus: Path, include: list[str], edits: list[dict], out: Path, client: Any, claude: ClaudeRunner, key: str
) -> list[dict]:
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        # One state dir and one corpus path for every level, so the ledger knows the cache the first level wrote.
        work = Path(tmp)
        for level in OVERLAY_LEVELS:
            shutil.rmtree(work / "corpus", ignore_errors=True)
            root = copy_corpus(corpus, work)
            sys_ = Systems(work, root, include, client, claude, key)
            eng = sys_.engine(ANSWER_MODELS[0], extra_toml="[overlay]\nmax_percent = 0\nmax_tokens = 0\n")
            eng.rebuild()
            eng.answer("Warm-up question that writes the cache of the snapshot.")
            total = sum(len(t.encode()) for t in sys_.files.values())
            changed = apply_edits(root, edits, level, total)
            files = select(root, tuple(include), (), False).files
            for e in edits:
                r = eng.answer(e["question"])
                q = {"type": "direct", "expected": [{"path": e["path"], "anchor": e["anchor"] if level else e["old"]}]}
                s = score(q, r, expected_ranges(q, files))
                rows.append(
                    {
                        "level": level,
                        "changed_percent": round(100 * changed / total, 2),
                        "edit": e["id"],
                        "overlay_bytes": r["overlay_bytes"],
                        "answer": r["answer"],
                        "citations": r["citations"],
                    }
                    | s
                )
    with (out / "overlay.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return rows


# --- report ------------------------------------------------------------------------------------------------------


def _pct(xs: list[bool]) -> str:
    return f"{100 * sum(xs) / len(xs):.0f}%" if xs else "n/a"


def summary(rows: list[dict], systems: list[str]) -> list[dict]:
    out = []
    for system in systems:
        rs = [r for r in rows if r["system"] == system]
        costs = [r.get("cost_usd") for r in rs]
        out.append(
            {
                "system": LABELS.get(system, system),
                "questions": len(rs),
                "errors": sum(1 for r in rs if "error" in r),
                **{
                    f"{g}_{m}": _pct([r[g][m] for r in rs])
                    for g in ("original", "adjudicated")
                    for m in ("file_hit", "line_overlap")
                },
                "median_seconds": sorted(r.get("seconds", 0) for r in rs)[len(rs) // 2] if rs else 0,
                "tokens": {
                    k: sum(r.get("tokens", {}).get(k, 0) for r in rs)
                    for k in ("uncached", "cached", "written", "output")
                },
                "cost_usd": None if None in costs else round(sum(costs), 6),
            }
        )
    return out


def chart(table: list[dict], path: Path) -> str:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return "Chart skipped: matplotlib is not installed (run with `uv run --group charts`)."
    names = [t["system"] for t in table]
    values = [
        float(t["adjudicated_line_overlap"].rstrip("%")) if t["adjudicated_line_overlap"] != "n/a" else 0 for t in table
    ]
    fig, ax = plt.subplots(figsize=(8, 0.5 + 0.5 * len(names)))
    ax.barh(names, values, color="#4C78A8")
    ax.set_xlim(0, 100)
    ax.set_xlabel("cited lines overlap the expected ones, % of questions (adjudicated)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return f"![accuracy by system]({path.name})"


def corpus_commit(corpus: Path) -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=corpus, capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else "not a git repository"


def write_report(out: Path, corpus: Path, rows: list, overlay: list, systems: list[str], dry: bool) -> Path:
    table = summary(rows, systems)
    title = "Benchmark report" + (" (DRY RUN with fake clients: not real results)" if dry else "")
    text = reporting.header(
        title,
        {
            "Corpus commit": corpus_commit(corpus),
            "Answering models": ", ".join(ANSWER_MODELS),
            "Grep agent models": ", ".join(CLAUDE_MODELS.values()),
            "Judge model": JUDGE_MODEL,
            "Embedding model": EMBEDDING_MODEL,
        },
    )
    text += "## Accuracy and cost\n\nEvery metric twice: against the original golden set and the adjudicated one.\n\n"
    text += "| system | questions | errors | file hit (orig / adj) | lines overlap (orig / adj) | median s | "
    text += "uncached | cached | written | output | cost $ |\n|---|---|---|---|---|---|---|---|---|---|---|\n"
    for t in table:
        tok = t["tokens"]
        cost = "tokens only" if t["cost_usd"] is None else f"{t['cost_usd']:.4f}"
        text += (
            f"| {t['system']} | {t['questions']} | {t['errors']} "
            f"| {t['original_file_hit']} / {t['adjudicated_file_hit']} "
            f"| {t['original_line_overlap']} / {t['adjudicated_line_overlap']} | {t['median_seconds']} | "
            f"{tok['uncached']:,} | {tok['cached']:,} | {tok['written']:,} | {tok['output']:,} | {cost} |\n"
        )
    text += "\n" + chart(table, out / "accuracy.png") + "\n\n"
    corrections = load_jsonl(out / "adjudication.jsonl") if (out / "adjudication.jsonl").is_file() else []
    text += (
        f"## Golden-set corrections\n\n{len(corrections)} corrections, logged with reasoning in adjudication.jsonl.\n\n"
    )
    if overlay:
        text += (
            "## Overlay degradation (cag-mcp on gpt-6-luna)\n\n| level % | changed % | questions | file hit | lines "
        )
        text += "overlap | verified citations |\n|---|---|---|---|---|---|\n"
        for level in OVERLAY_LEVELS:
            rs = [r for r in overlay if r["level"] == level]
            ratios = [r["verified_ratio"] for r in rs if r["verified_ratio"] is not None]
            verified = f"{100 * sum(ratios) / len(ratios):.0f}%" if ratios else "n/a"
            changed = rs[0]["changed_percent"] if rs else "n/a"
            text += (
                f"| {level} | {changed} | {len(rs)} | {_pct([r['file_hit'] for r in rs])} "
                f"| {_pct([r['line_overlap'] for r in rs])} | {verified} |\n"
            )
    report = out / "REPORT.md"
    report.write_text(text)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True, help="corpus directory (never modified)")
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--edits", type=Path, help="edits for the overlay degradation run")
    ap.add_argument("--include", default="**/*.md", help="comma-separated glob masks of the corpus files")
    ap.add_argument("--systems", default=",".join(SYSTEMS), help=f"comma-separated subset of {', '.join(SYSTEMS)}")
    ap.add_argument("--out", type=Path, help="results directory (default benchmarks/results/<UTC date>)")
    ap.add_argument("--dry-run", action="store_true", help="fake OpenAI client and fake claude, no network")
    args = ap.parse_args(argv)

    systems = args.systems.split(",")
    if unknown := set(systems) - set(SYSTEMS):
        raise SystemExit(f"unknown systems: {sorted(unknown)}")
    questions = load_jsonl(args.questions)
    validate_questions(questions)
    include = args.include.split(",")
    if args.dry_run:
        client, claude, key = BenchClient(), fake_claude, ""
    else:
        key = os.environ.get("CAG_MCP_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        url = os.environ.get("CAG_MCP_URL", "https://api.openai.com/v1")
        client, claude = provider.make_client("openai", key, url), real_claude
    out = args.out or HERE / "results" / datetime.now(UTC).strftime("%Y-%m-%d")
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        sys_ = Systems(work, copy_corpus(args.corpus, work), include, client, claude, key)
        rows = run_questions(sys_, systems, questions, out, claude)
    with (out / "results.jsonl").open("w") as f:  # rewritten with the adjudicated scores
        f.writelines(json.dumps(r, default=str) + "\n" for r in rows)
    overlay = run_overlay(args.corpus, include, load_jsonl(args.edits), out, client, claude, key) if args.edits else []
    report = write_report(out, args.corpus, rows, overlay, systems, args.dry_run)
    print(f"report: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
