"""Benchmark harness: cag-mcp against the alternatives on a real corpus (PRD section 12).

    uv run --group charts benchmarks/run.py --corpus ~/proj/work/loop-manager --questions questions.jsonl
    uv run benchmarks/run.py --corpus DIR --questions FILE --dry-run      # fake clients, no network, no key

Questions file, one JSON object per line:
    {"id": "q1", "type": "direct|paraphrased|multi|unanswered", "question": "...",
     "expected": [{"path": "docs/a.md", "anchor": "a verbatim line or phrase of that file"}]}
Edits file for the overlay degradation run (--edits), one JSON object per line:
    {"id": "e1", "path": "docs/a.md", "old": "text in the file", "new": "replacement",
     "question": "a question about the changed fact that asks for a short answer", "anchor": "verbatim text of the
     new fact", "old_fact": "the fact as `old` states it", "new_fact": "the fact as `new` states it",
     "old_answers": ["optional: other accepted short answers"], "new_answers": ["..."]}

The corpus is never modified in place: every system works on a temporary copy that holds only the selected regular
files, never a `.git` pointer, a `.claude/` directory or the generated `.cag-mcp.toml`. The Claude systems (grep
agent, judge) run `claude -p` read-only in a second clean copy, which the engine never writes to: restricted mode
(file tools confined to the copy, no user, project or local settings), safe mode (no hooks except managed ones, no
CLAUDE.md, skills, plugins or other customizations; normal authentication), built-in tools limited to Read, Grep
and Glob, no MCP servers, `dontAsk` permission mode, and JSON output validated against a schema.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from cag_mcp import citations, provider, reporting
from cag_mcp.corpus import attr, file_block, render_prefix, select
from cag_mcp.engine import Engine
from cag_mcp.fake import FakeClient

HERE = Path(__file__).resolve().parent
ANSWER_MODELS = ("gpt-6-luna", "gpt-6.1-terra")
CLAUDE_MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}
JUDGE_MODEL = "claude-opus-5-5"
SYSTEMS = (
    [f"cag:{m}" for m in ANSWER_MODELS]
    + ["naive-vector:gpt-6-luna", "full-nocache:gpt-6-luna"]
    + [f"grep:{k}" for k in CLAUDE_MODELS]
)
LABELS = {"naive-vector:gpt-6-luna": "naive vector baseline (gpt-6-luna)"}
OVERLAY_LEVELS = (0, 5, 10, 25, 50)
QUESTION_TYPES = ("direct", "paraphrased", "multi", "unanswered")
ARTIFACTS = ("REPORT.md", "results.jsonl", "adjudication.jsonl", "overlay.jsonl", "accuracy.png")  # one run's files
# Never part of the measured corpus or its copy: Claude Code settings and hooks, and the file the harness generates.
BENCH_EXCLUDE = ("**/.claude/**", ".cag-mcp.toml")
CITE_PROMPT = (
    "Answer the question from the documentation in the current directory, briefly. Each citation's path is "
    "relative to the current directory and its quote is a short verbatim excerpt of that file. Set answered to "
    "false when the documentation does not answer the question.\n\nQuestion: "
)
JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["correct", "reasoning"],
    "properties": {"correct": {"type": "boolean"}, "reasoning": {"type": "string"}},
}
# (argv, working directory, prompt sent on stdin) -> the parsed `--output-format json` envelope
ClaudeRunner = Callable[[list[str], Path, str], dict[str, Any]]


class ClaudeError(Exception):
    """`claude -p` failed, or its reply holds no valid structured output."""


# --- inputs ------------------------------------------------------------------------------------------------------


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate_questions(questions: list[dict[str, Any]]) -> None:
    ids = [q.get("id") for q in questions]
    if dups := sorted({str(i) for i in ids if ids.count(i) > 1}):  # the golden set is keyed by id
        raise SystemExit(f"duplicate question ids: {', '.join(dups)}")
    for q in questions:
        missing = {"id", "type", "question", "expected"} - q.keys()
        if missing:
            raise SystemExit(f"question {q.get('id', '?')}: missing {sorted(missing)}")
        if q["type"] not in QUESTION_TYPES:
            raise SystemExit(f"question {q['id']}: type must be one of {QUESTION_TYPES}")


def copy_corpus(corpus: Path, into: Path, include: list[str]) -> Path:
    """A temporary copy of the selected regular files only: no symlinks, no `.claude/` settings or hooks."""
    target = into / "corpus"
    for rel, text in select(corpus, tuple(include), BENCH_EXCLUDE, respect_gitignore=False).files.items():
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        (target / rel).write_bytes(text.encode())
    return target


def expected_ranges(q: dict[str, Any], files: dict[str, str]) -> list[tuple[str, int | None, int | None]]:
    out = []
    for e in q["expected"]:
        found = citations.locate(files.get(e["path"], ""), e.get("anchor", "")) if e.get("anchor") else None
        out.append((e["path"], *(found or (None, None))))
    return out


# --- scoring -----------------------------------------------------------------------------------------------------


def score(q: dict[str, Any], result: dict[str, Any], expected: list[tuple[str, int | None, int | None]]) -> dict:
    if "error" in result:  # a failed call is never right
        return {"file_hit": False, "line_overlap": False, "verified_ratio": None}
    cited = [c for c in result.get("citations", []) if c.get("verified")]
    if q["type"] == "unanswered":
        correct = not result.get("answered", True)
        return {"file_hit": correct, "line_overlap": correct, "verified_ratio": _ratio(result)}
    answered = bool(result.get("answered"))  # an abstention that quotes the expected line is still not an answer
    file_hit = answered and any(c["path"] == p for c in cited for p, _, _ in expected)
    overlap = answered and any(
        c["path"] == p and s is not None and c["start"] <= e and s <= c["end"] for c in cited for p, s, e in expected
    )
    return {"file_hit": file_hit, "line_overlap": overlap, "verified_ratio": _ratio(result)}


def _ws(text: str) -> str:
    """Text with its whitespace collapsed, as `citations.locate` matches a quote (case kept)."""
    return " ".join(text.split())


def _norm(text: str) -> str:
    """Text as answers are compared: whitespace collapsed, case folded."""
    return _ws(text).casefold()


def _facts(text: str, fact: str) -> list[tuple[int, int]]:
    """Where `fact` stands in `text` as a whole value, whitespace collapsed in both and case ignored (spans in
    `_ws(text)`): not inside a longer word or number, so `3.13` is not in `3.130`, `13.13` or `3.13.1`."""
    pattern = rf"(?<![\w.]){re.escape(_ws(fact))}(?!\w|\.\w)"
    return [m.span() for m in re.finditer(pattern, _ws(text), re.IGNORECASE)]


def _source_span(text: str, quote: str) -> tuple[int, int] | None:
    """The character span in `text` of the first whitespace-collapsed match of `quote`, as `citations.locate` finds
    it (end exclusive)."""
    at = [i for i, ch in enumerate(text) if not ch.isspace() or (i and not text[i - 1].isspace())]
    i = "".join(" " if text[k].isspace() else text[k] for k in at).find(needle := _ws(quote))
    return (at[i], at[i + len(needle) - 1] + 1) if needle and i >= 0 else None


def has_fact(text: str, fact: str) -> bool:
    """Whether `text` holds `fact` as a whole value (`_facts`)."""
    return bool(_facts(text, fact))


def _answer_form(text: str) -> str:
    """A short answer as answers and their accepted forms are compared: normalized as `_norm`, surrounding quotes and a
    final period stripped."""
    return _norm(text).strip(" .\"'`")


def states_fact(result: dict[str, Any], forms: list[str]) -> bool:
    """Whether an answer is the level's version of the fact the question asks about: the whole answer, normalized and
    stripped of surrounding quotes and a final period, is one of `forms`, normalized alike (`_answer_form`; its fact,
    `old_fact` at level 0 and `new_fact` above it, and the edit's other accepted forms of it). The question asks for
    that short answer; a sentence that only mentions the fact (`3.13 is optional; it requires 3.11`), a longer value
    (`3.130`) or an answer naming both versions is not it."""
    return bool(result.get("answered")) and _answer_form(result.get("answer", "")) in {_answer_form(f) for f in forms}


def quotes_fact(result: dict[str, Any], text: str, path: str, anchor: str, fact: str) -> bool:
    """Whether an answer cites the level's fact itself: a verified citation of `path` whose quote, at the place in the
    file's `text` the citation verifier resolved it to (its first whitespace-collapsed match, as `citations.locate`
    finds it), spans an occurrence of `fact` that is a whole value in that text (`_facts`) and lies within the expected
    `anchor` (its first match, as `expected_ranges` finds it). The boundaries are checked in the file, not in the quote
    alone: `Avoid Python 3.13` verifies against `Avoid Python 3.130.` but quotes the start of a longer value, and so
    does `Python 3.13` when its first match is that aside, even if a later match is the edited fact. A quote of other
    text on the expected lines (the start the two versions share, an aside added beside the edit) or of the fact
    elsewhere verifies, and may overlap those lines, but does not show the fact."""
    body, mark = _ws(text), _ws(anchor)
    at = body.find(mark)
    if not result.get("answered") or at < 0 or not mark:
        return False
    facts = [(s, e) for s, e in _facts(text, fact) if at <= s and e <= at + len(mark)]
    for c in result.get("citations", []):
        quote = _ws(c["quote"]) if c.get("verified") and c["path"] == path else ""
        i = body.find(quote) if quote else -1
        if i >= 0 and any(i <= s and e <= i + len(quote) for s, e in facts):
            return True
    return False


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


def _billing(usage: provider.Usage | None, cost: float | None) -> dict[str, Any]:
    """A request's billing for its row. Token counts and dollars are known independently: `tokens` and `cost_usd`
    are present only when known, and `tokens_complete` / `cost_complete` say whether the row's whole billing is."""
    out: dict[str, Any] = {"tokens_complete": usage is not None, "cost_complete": cost is not None}
    if usage is not None:
        out["tokens"] = _usage_dict(usage)
    if cost is not None:
        out["cost_usd"] = cost
    return out


def _with_embeddings(billing: dict[str, Any], tokens: int) -> dict[str, Any]:
    """A naive-baseline row's billing plus the embeddings it paid for; with no generation billing, theirs alone."""
    cost = provider.embedding_cost_usd(tokens)
    known = [c for c in (billing.get("cost_usd"), cost) if c is not None]
    out = billing | {
        "tokens": billing.get("tokens", {}) | {"embedding": tokens},
        "tokens_complete": billing.get("tokens_complete", False),  # no generation billing: its part is unknown
        "cost_complete": billing.get("cost_complete", False) and cost is not None,
        "embedding_cost_usd": cost,
    }
    out.pop("cost_usd", None)
    return out | ({"cost_usd": sum(known)} if known else {})


class Systems:
    def __init__(
        self, workdir: Path, corpus: Path, include: list[str], client: Any, claude: ClaudeRunner | None, key: str
    ):
        """`corpus` is the temporary copy made by copy_corpus."""
        self.workdir, self.corpus, self.include = workdir, corpus, include
        self.client, self.claude, self.key = client, claude, key
        self.files = select(corpus, tuple(include), BENCH_EXCLUDE, respect_gitignore=False).files
        self._engines: dict[str, Engine] = {}
        self._chunks: list[dict[str, Any]] | None = None
        # The Claude callers' own clean copy: the engine writes its .cag-mcp.toml into `corpus`, never into this one.
        self.claude_dir = workdir / "claude-corpus"
        for rel, text in self.files.items() if claude else ():
            (self.claude_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.claude_dir / rel).write_bytes(text.encode())

    def engine(self, model: str, root: Path | None = None, extra_toml: str = "") -> Engine:
        key = f"{model}:{root}"
        if key not in self._engines:
            root = root or self.corpus
            (root / ".cag-mcp.toml").write_text(
                extra_toml
                + f"[corpus.default]\ninclude = {json.dumps(self.include)}\nexclude = {json.dumps(BENCH_EXCLUDE)}\n"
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
        try:
            r = self.engine(model).answer(question)
        except provider.ProviderError as e:
            if hasattr(e, "usage"):  # the request was answered, but its answer was unusable
                e.incurred = _billing(e.usage, e.cost_usd)
            raise
        return {"answer": r["answer"], "answered": r["answered"], "citations": r["citations"]} | _billing(
            r["usage"], r["cost_usd"]
        )

    def _answer_with(self, model: str, prefix: str, question: str) -> dict:
        request = provider.build_request(
            model=model,
            prefix=prefix,
            tail=[f"Question: {question}"],
            ttl="30m",
            effort=provider.reasoning_effort(model, None),
            cache=False,
        )
        response = provider.create(self.client, request, self.key)
        usage = provider.usage_of(response) if provider.usage_known(response) else None
        cost = None if usage is None else provider.cost_usd(usage, provider.prices_for(model), "30m")  # per request
        billed = _billing(usage, cost)
        try:
            answer = provider.parse_answer(response)
        except provider.ProviderError as e:  # answered, but the answer was unusable
            e.incurred = billed
            raise
        return {
            "answer": answer["answer"],
            "answered": answer["answered"],
            "citations": citations.resolve(answer["citations"], self.files.get),
        } | billed

    def _full_nocache(self, model: str, question: str) -> dict[str, Any]:
        return self._answer_with(model, render_prefix(self.files)[0].decode(), question)

    def _naive_vector(self, model: str, question: str, k: int = 8, lines_per_chunk: int = 40) -> dict[str, Any]:
        """Deliberately naive: fixed-size line chunks, one embedding each, brute-force cosine, top-k."""
        embed_tokens = 0
        try:
            if self._chunks is None:
                chunks = []
                for path, text in self.files.items():
                    lines = text.splitlines()
                    for i in range(0, max(len(lines), 1), lines_per_chunk):
                        chunks.append({"path": path, "text": "\n".join(lines[i : i + lines_per_chunk])})
                for i in range(0, len(chunks), 256):
                    batch = chunks[i : i + 256]
                    vecs, n = provider.embed(self.client, [c["text"] or " " for c in batch], api_key=self.key)
                    embed_tokens += n
                    for c, v in zip(batch, vecs, strict=True):
                        c["vec"] = v
                self._chunks = chunks  # published only once every batch has its vectors
            (qv,), n = provider.embed(self.client, [question], api_key=self.key)
            embed_tokens += n
            top = sorted(self._chunks, key=lambda c: -_cosine(qv, c["vec"]))[:k]
            prefix = "Excerpts of the documentation follow; cite the file paths given.\n" + "".join(
                file_block(c["path"], c["text"]) for c in top
            )
            result = self._answer_with(model, prefix, question)
        except Exception as e:  # the index outlives a failure: its row keeps the embeddings billed so far
            gen = getattr(e, "incurred", None)  # the generation's own billing, when its response came back
            if gen or embed_tokens:
                e.incurred = _with_embeddings(gen or {}, embed_tokens)
            raise
        return _with_embeddings(result, embed_tokens)

    def _grep(self, which: str, question: str) -> dict[str, Any]:
        out = self.claude(
            claude_args(CLAUDE_MODELS[which], provider.ANSWER_SCHEMA), self.claude_dir, CITE_PROMPT + question
        )
        billing = claude_billing(out)
        try:
            answer = structured(out)
        except ClaudeError as e:  # a reply with an error can still carry what it billed
            e.incurred = billing
            raise
        cites = answer.get("citations")
        if not (
            isinstance(answer.get("answer"), str)
            and isinstance(answer.get("answered"), bool)
            and isinstance(cites, list)
            and all(
                isinstance(c, dict) and isinstance(c.get("path"), str) and isinstance(c.get("quote"), str)
                for c in cites
            )
        ):
            e = ClaudeError("the grep agent's structured output does not match the answer schema")
            e.incurred = billing
            raise e
        return {
            "answer": answer["answer"],
            "answered": answer["answered"],
            # the grep agent cites raw relative paths; resolve() reads the prompt form, so give it that
            "citations": citations.resolve(
                [{"path": attr(c["path"]), "quote": c["quote"]} for c in cites], self.files.get
            ),
        } | billing


def _cosine(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb) if na and nb else 0.0


def claude_args(model: str, schema: dict[str, Any]) -> list[str]:
    """`claude -p` read-only in the working directory; the prompt goes on stdin."""
    return [
        "claude",
        "-p",
        "--model",
        model,
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(schema),
        "--restricted",  # file tools confined to the working directory; only managed settings and --settings load
        "--safe-mode",  # no hooks, CLAUDE.md, skills, plugins, agents or other customizations; authentication as usual
        "--tools",  # the only built-in tools available: no Bash, Edit, Write or web tools
        "Read,Grep,Glob",
        "--permission-mode",  # every call that would prompt is denied, e.g. a read outside the working directory
        "dontAsk",
        "--strict-mcp-config",  # no MCP servers from any configuration
        "--disallowedTools",
        "mcp__*",
        "--no-session-persistence",
    ]


def claude_billing(envelope: dict[str, Any]) -> dict[str, Any]:
    """What a `claude -p` reply billed, for its row: its token usage and its dollar amount, each read on its own."""
    usage, cost = envelope.get("usage"), envelope.get("total_cost_usd")
    known = isinstance(cost, int | float) and not isinstance(cost, bool)
    names = {
        "uncached": "input_tokens",
        "cached": "cache_read_input_tokens",
        "written": "cache_creation_input_tokens",
        "output": "output_tokens",
    }
    usage = usage if isinstance(usage, dict) else {}
    tokens = {k: usage[n] for k, n in names.items() if type(usage.get(n)) is int}  # observed counts only
    # complete only when the basic input and output counts were reported; absent cache counts are then zero
    complete = "uncached" in tokens and "output" in tokens
    out: dict[str, Any] = {"tokens_complete": complete, "cost_complete": known}
    if complete:
        tokens = {k: tokens.get(k, 0) for k in names}
    if tokens:
        out["tokens"] = tokens
    return out | ({"cost_usd": float(cost)} if known else {})


def structured(envelope: dict[str, Any]) -> dict[str, Any]:
    """The schema-validated reply of a `--output-format json --json-schema` run."""
    if envelope.get("is_error") or envelope.get("subtype", "success") != "success":
        raise ClaudeError(f"claude reported an error: {str(envelope.get('result', envelope.get('subtype')))[:500]}")
    data = envelope.get("structured_output")
    if not isinstance(data, dict):
        raise ClaudeError("claude returned no structured output")
    return data


def real_claude(args: list[str], cwd: Path, prompt: str) -> dict[str, Any]:
    try:
        out = subprocess.run(args, cwd=cwd, input=prompt, capture_output=True, text=True, timeout=900, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        raise ClaudeError(f"claude did not run: {e}") from None
    try:
        envelope = json.loads(out.stdout)
    except ValueError:
        envelope = None
    if out.returncode != 0:
        if isinstance(envelope, dict) and envelope.get("type") == "result":  # an error reply: structured() refuses it
            return envelope | {"is_error": True}  # and its billing stays readable
        raise ClaudeError(f"claude exited with {out.returncode}: {(out.stderr or out.stdout)[-500:]}")
    if envelope is None:
        raise ClaudeError(f"claude printed no JSON: {out.stdout[-500:]}")
    if not isinstance(envelope, dict):
        raise ClaudeError("claude printed JSON that is not an object")
    return envelope


def _envelope(body: dict[str, Any]) -> dict[str, Any]:
    """The shape of a successful `claude -p --output-format json --json-schema` reply."""
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "num_turns": 2,
        "result": json.dumps(body),
        "structured_output": body,
        "session_id": "fake",
        "total_cost_usd": None,  # the fake has no prices; the real CLI reports a number
        "usage": {"input_tokens": 100, "cache_read_input_tokens": 0, "output_tokens": 20},
    }


def fake_claude(args: list[str], cwd: Path, prompt: str) -> dict[str, Any]:
    """A stand-in for `claude -p`: a grep agent picks the line sharing most words; the judge accepts verified quotes."""
    if '"correct"' in args[args.index("--json-schema") + 1]:
        verdict = '"verified": true' in prompt and '"type": "unanswered"' not in prompt
        return _envelope(
            {"correct": verdict, "reasoning": "fake judge: trusts verified citations of answerable questions"}
        )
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
    return _envelope(body)


# --- adjudication ------------------------------------------------------------------------------------------------


def judge(claude: ClaudeRunner, corpus: Path, files: dict[str, str], q: dict[str, Any], result: dict) -> dict:
    """A judge reads the cited lines and decides whether the answer is right despite the golden set.

    Raises ClaudeError when the judge cannot give a verdict; that is never read as a verdict.
    """
    cited = []
    for c in result.get("citations", []):
        lines = files.get(c["path"], "").splitlines()
        text = "\n".join(lines[c["start"] - 1 : c["end"]]) if c.get("verified") else "(quote not found)"
        cited.append({"path": c["path"], "verified": bool(c.get("verified")), "lines": text})
    prompt = (
        "You judge a benchmark answer. A question, the expected sources, a system's answer and the lines it cited "
        "follow. Read the cited lines (and the files in the current directory if needed) and decide whether the "
        "answer is right.\n\n"
        + json.dumps(
            {"question": q, "answer": result.get("answer"), "answered": result.get("answered"), "cited": cited}
        )
    )
    verdict = structured(claude(claude_args(JUDGE_MODEL, JUDGE_SCHEMA), corpus, prompt))
    if not isinstance(verdict.get("correct"), bool) or not isinstance(verdict.get("reasoning"), str):
        raise ClaudeError("the judge's structured output does not match its schema")
    return {"correct": verdict["correct"], "reasoning": verdict["reasoning"]}


def adjudicate(
    q: dict[str, Any], gold: dict[str, Any], accepted: list[tuple[str, dict, str]], files: dict[str, str]
) -> list[dict[str, Any]]:
    """Settle one question of the shared golden set from every answer the judge accepted; one log record each.

    `accepted` holds (system, result, reasoning) for every accepted mismatch of the question, collected before any
    change, so the outcome does not depend on the order of the systems. When the judge accepted both an answer and an
    abstention, the original answerability stays and the verdicts that contradict it are declined. An unanswered
    question becomes answerable only with an expected range that resolves in the corpus.
    Each record's `outcome`: `changed` (it changed the golden set), `already` (the golden set already says so) or
    `declined` (it could not be applied, `note` says why).
    """
    answerable = q["type"] != "unanswered"
    conflict = len({bool(r.get("answered")) for _, r, _ in accepted}) > 1
    records = []
    for system, result, reasoning in accepted:
        rec: dict[str, Any] = {"question": q["id"], "system": system, "added": [], "reasoning": reasoning}
        answered = bool(result.get("answered"))
        if conflict and answered != answerable:
            rec |= {
                "outcome": "declined",
                "note": "the judge accepted both an answer and an abstention for this "
                "question; the original answerability stays",
            }
        elif not answered:  # an accepted abstention on an answerable question
            changed = gold["type"] != "unanswered"
            gold["type"] = "unanswered"  # its expected sources stay, unread by an unanswered score
            rec |= {
                "outcome": "changed" if changed else "already",
                "note": "the golden set expected an answer; the judge accepted the abstention",
            }
        else:
            cited = [{"path": c["path"], "anchor": c["quote"]} for c in result["citations"] if c.get("verified")]
            resolvable = [
                e
                for e, (_, start, _) in zip(cited, expected_ranges({"expected": cited}, files), strict=True)
                if start is not None
            ]
            added = [e for e in resolvable if e not in gold["expected"]]
            if gold["type"] == "unanswered" and not resolvable:
                rec |= {
                    "outcome": "declined",
                    "note": "the judge accepted an answer to a question the golden set "
                    "marks unanswered, but no citation of it resolves to lines of the corpus; it stays unanswered",
                }
            elif not resolvable:
                rec |= {
                    "outcome": "declined",
                    "note": "the judge accepted the answer, but no citation of it resolves "
                    "to lines of the corpus, so there is no source to add",
                }
            else:
                retyped = gold["type"] == "unanswered"  # a change of answerability alone is a correction too
                if retyped:
                    gold["type"] = "answered-by-adjudication"
                    rec["note"] = "the golden set said unanswered; the judge accepted the answer"
                gold["expected"] += added
                rec |= {"outcome": "changed" if added or retyped else "already", "added": added}
        records.append(rec)
    return records


# --- the runs ----------------------------------------------------------------------------------------------------


def run_questions(sys_: Systems, systems: list[str], questions: list[dict], out: Path, claude: ClaudeRunner) -> list:
    """Ask every question of every system, judge the mismatches, settle the golden set from every verdict, then
    score every row against both golden sets."""
    validate_questions(questions)
    rows = []
    gold = {q["id"]: {"type": q["type"], "expected": list(q["expected"])} for q in questions}
    accepted: dict[str, list[tuple[str, dict, str]]] = {q["id"]: [] for q in questions}
    with (out / "results.jsonl").open("w") as rf:
        for system in systems:
            for q in questions:
                try:
                    result = sys_.ask(system, q["question"])
                except Exception as e:  # one failing system or question must not end the run
                    result = {"error": provider.redact(str(e), sys_.key), "citations": []}
                    result |= getattr(e, "incurred", {})  # usage billed before the failure
                    # complete when the failed request's billing is known or the provider refused it unbilled
                    for k in ("tokens_complete", "cost_complete"):
                        result[k] = bool(result.get(k) or getattr(e, "unbilled", False))
                exp = expected_ranges(q, sys_.files)
                row = {"system": system, "label": LABELS.get(system, system), "question": q["id"], "type": q["type"]}
                row |= result | {"original": score(q, result, exp)}
                # a mismatch: no overlap with the expected lines, or `answered` disagrees with the golden set
                answerable = q["type"] != "unanswered"
                mismatch = not row["original"]["line_overlap"] or bool(result.get("answered")) != answerable
                if mismatch and "error" not in result:
                    try:
                        row["judge"] = judge(claude, sys_.claude_dir, sys_.files, q, result)
                    except ClaudeError as e:
                        row["judge"] = {"error": str(e)}
                    if row["judge"].get("correct"):
                        accepted[q["id"]].append((system, result, row["judge"]["reasoning"]))
                rows.append(row)
                rf.write(json.dumps(row) + "\n")
    with (out / "adjudication.jsonl").open("w") as af:
        for q in questions:
            af.writelines(json.dumps(r) + "\n" for r in adjudicate(q, gold[q["id"]], accepted[q["id"]], sys_.files))
    by_id = {q["id"]: q for q in questions}
    for row in rows:  # second scoring of every row, against the adjudicated golden set
        q = by_id[row["question"]] | gold[row["question"]]
        row["adjudicated"] = score(q, row, expected_ranges(q, sys_.files))
    return rows


def _selected_path(root: Path, files: dict[str, str], rel: str, what: str) -> Path:
    """`rel` as a selected regular file inside the copy; anything else is refused before it is written."""
    path = root / rel
    if (
        rel not in files
        or Path(rel).is_absolute()
        or ".." in Path(rel).parts
        or path.is_symlink()
        or not path.is_file()
        or path.resolve() != root.resolve() / rel
    ):
        raise SystemExit(f"{what}: `{rel}` is not a selected regular file of the corpus copy")
    return path


def changed_bytes(old: dict[str, str], new: dict[str, str]) -> int:
    """Bytes of the lines that differ between two versions of the selected files (new lines, and removed ones)."""
    total = 0
    for path in old.keys() | new.keys():
        a = old.get(path, "").splitlines(keepends=True)
        b = new.get(path, "").splitlines(keepends=True)
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if tag != "equal":
                total += sum(len(x.encode()) for x in b[j1:j2]) or sum(len(x.encode()) for x in a[i1:i2])
    return total


def apply_edits(root: Path, files: dict[str, str], edits: list[dict], level: int) -> dict[str, str]:
    """Apply the fact edits, then rewrite whole lines until about `level`% of the selected bytes changed.

    `files` are the selected files of the copy at `root`; only those are written. Returns the new contents.
    Each edit's expected fact (`old` at level 0, `anchor` above) must first match, as citations resolve, inside the very
    text the edit put there, or else the level is refused: a quote of an earlier copy of the same text would be scored
    as the edited fact. An edit whose `new` text is its `old` one or keeps all of it, or whose anchor is also part of
    the `old` text (whitespace normalized, as citations match), is refused too: it would score the original fact as the
    edited one. So is an edit without `old_fact` and `new_fact`, the fact the question asks about before and after it,
    unless `old_fact` is part of `old` and not of `new`, and `new_fact` part of the anchor and not of `old`, each as a
    whole value (`has_fact`, as quotes are scored): only then does stating or quoting it tell the two versions apart.
    The optional `old_answers` and `new_answers`, the other short answers accepted for each version, must each state
    their own fact and not the other.
    """
    new = dict(files)
    spans: dict[str, tuple[str, int, int]] = {}  # edit id -> (path, start, end) offsets of the text it put there
    for e in edits:
        _selected_path(root, files, e["path"], f"edit {e['id']}")
        path, text = e["path"], new[e["path"]]
        at = text.find(e["old"])
        if at < 0:
            raise SystemExit(f"edit {e['id']}: `old` text not found in {path}")
        fact = e["new"] if level else e["old"]
        old, new_fact, anchor = (" ".join(e[k].split()) for k in ("old", "new", "anchor"))  # as citations match
        if new_fact == old:
            raise SystemExit(f"edit {e['id']}: its `new` text is its `old` text, so it changes no fact")
        if old in new_fact:
            raise SystemExit(
                f"edit {e['id']}: its `new` text keeps the whole `old` text, so the original fact stays to be quoted"
            )
        if level and anchor not in new_fact:
            raise SystemExit(f"edit {e['id']}: its anchor `{e['anchor']}` is not part of its `new` text")
        if anchor in old:
            raise SystemExit(
                f"edit {e['id']}: its anchor `{e['anchor']}` is also part of its `old` text, so it does not tell the "
                "edited fact from the original"
            )
        if level:  # the facts are scored at every level; run_overlay checks every level before it asks
            if missing := [k for k in ("old_fact", "new_fact") if not isinstance(e.get(k), str) or not e[k].strip()]:
                raise SystemExit(
                    f"edit {e['id']}: no {' or '.join(f'`{k}`' for k in missing)}: the fact the question asks "
                    "about, as the `old` and the `new` text state it"
                )
            was, now = e["old_fact"], e["new_fact"]
            if not has_fact(old, was) or has_fact(new_fact, was):
                raise SystemExit(
                    f"edit {e['id']}: its `old_fact` `{was}` must be part of its `old` text and not of its "
                    "`new` one, or the edit does not change the fact the question asks about"
                )
            if not has_fact(anchor, now) or has_fact(old, now):
                raise SystemExit(
                    f"edit {e['id']}: its `new_fact` `{now}` must be part of its anchor (and so of its `new` "
                    "text) and not of its `old` text, or a quote or answer of it does not show the edit"
                )
            for k, mine, other in (("old_answers", was, now), ("new_answers", now, was)):
                forms = e.get(k, [])
                if not isinstance(forms, list) or not all(
                    isinstance(f, str) and has_fact(f, mine) and not has_fact(f, other) for f in forms
                ):
                    raise SystemExit(
                        f"edit {e['id']}: its `{k}` must be a list of short answers that each state `{mine}` and not "
                        f"`{other}`"
                    )
        delta = len(fact) - len(e["old"])
        for k, (p, s, end) in spans.items():
            if p != path or end <= at:
                continue
            if s < at + len(e["old"]):
                raise SystemExit(f"edit {e['id']}: its `old` text overlaps the text of edit {k}")
            spans[k] = (p, s + delta, end + delta)
        new[path] = text[:at] + fact + text[at + len(e["old"]) :]
        spans[e["id"]] = (path, at, at + len(fact))
    for e in edits:  # a citation resolves to the anchor's first match, which must be the text the edit put there
        p, s, end = spans[e["id"]]
        found = _source_span(new[p], e["anchor"] if level else e["old"])
        if found and not s <= found[0] <= found[1] <= end:
            raise SystemExit(
                f"edit {e['id']}: `{e['anchor'] if level else e['old']}` first matches in {p} outside the text the "
                f"edit puts there at the {level}% level, so a citation of it resolves to that earlier copy"
            )
    lines_of = {  # 1-based line range of each edited text; padding never adds or removes lines
        k: (p, new[p].count("\n", 0, s) + 1, new[p].count("\n", 0, max(s, end - 1)) + 1)
        for k, (p, s, end) in spans.items()
    }
    target = sum(len(t.encode()) for t in files.values()) * level / 100
    changed = changed_bytes(files, new)
    protected: dict[str, set[int]] = {}  # the lines of every edited fact stay as they are
    for p, first, last in lines_of.values():
        protected.setdefault(p, set()).update(range(first, last + 1))
    for rel in sorted(new) if level else ():
        lines = new[rel].splitlines(keepends=True)
        for i, line in enumerate(lines):
            if changed >= target:
                break
            if line.strip() and i + 1 not in protected.get(rel, ()):
                lines[i] = line[:-1] + " (revised)\n" if line.endswith("\n") else line + " (revised)"
                changed += len(lines[i].encode())
        new[rel] = "".join(lines)
    for e in edits:  # the level is scored against each expected fact, located as citations are
        p, first, last = lines_of[e["id"]]
        anchor = e["anchor"] if level else e["old"]
        found = citations.locate(new[p], anchor)
        if not found:
            raise SystemExit(f"edit {e['id']}: `{anchor}` is not in {p} at the {level}% level")
        if not first <= found[0] <= found[1] <= last:
            raise SystemExit(
                f"edit {e['id']}: `{anchor}` resolves to lines {found[0]}-{found[1]} of {p}, not to the edited "
                f"lines {first}-{last}, at the {level}% level"
            )
    for rel, text in new.items():
        if text != files[rel]:
            _selected_path(root, files, rel, "padding").write_bytes(text.encode())
    return new


class _Sent:
    """`client` that keeps the last Responses request sent through it (`last`), so the size of the prefix an answer
    used is counted on that very request, with its schema and reasoning settings."""

    def __init__(self, client: Any):
        self.client, self.last = client, None
        self.responses = SimpleNamespace(create=self._create, input_tokens=client.responses.input_tokens)

    def _create(self, **request: Any) -> Any:
        self.last = request
        return self.client.responses.create(**request)


def run_overlay(
    work: Path, corpus: Path, include: list[str], edits: list[dict], out: Path, client: Any, key: str
) -> list[dict]:
    """cag-mcp on gpt-6-luna at every edit level, over one snapshot.

    `work` is the directory of the question run: the copy is recreated at the same path with the same state
    directory, so the snapshot and cache that the measured questions wrote (or else level 0's own questions on the
    unchanged copy) are the base, and the ledger knows them. Every later level should answer from that snapshot with
    the edits in the overlay; check_overlay records each row that does not. There is no warm-up call.
    """
    with tempfile.TemporaryDirectory() as scratch:  # every level's edits are checked before any request is sent
        root = copy_corpus(corpus, Path(scratch), include)
        selected = select(root, tuple(include), BENCH_EXCLUDE, respect_gitignore=False).files
        for level in OVERLAY_LEVELS:
            apply_edits(root, selected, edits, level)
    rows, sent = [], _Sent(client)
    for level in OVERLAY_LEVELS:
        if (work / "corpus").exists():
            shutil.rmtree(work / "corpus")
        root = copy_corpus(corpus, work, include)
        sys_ = Systems(work, root, include, sent, None, key)
        eng = sys_.engine(ANSWER_MODELS[0], extra_toml="[overlay]\nmax_percent = 0\nmax_tokens = 0\n")
        files = apply_edits(root, sys_.files, edits, level)
        changed = changed_bytes(sys_.files, files)
        total = sum(len(t.encode()) for t in sys_.files.values())
        for e in edits:
            base = {"level": level, "changed_percent": round(100 * changed / total, 2), "edit": e["id"]}
            # the fact this level's answer should give, and the short answers accepted for it
            fact, forms = (
                (e["new_fact"], e.get("new_answers", [])) if level else (e["old_fact"], e.get("old_answers", []))
            )
            q = {"type": "direct", "expected": [{"path": e["path"], "anchor": e["anchor"] if level else e["old"]}]}
            started, sent.last = time.monotonic(), None
            try:
                r = eng.answer(e["question"])
            except Exception as ex:  # recorded, never counted as fast, cheap or right
                billed = _billing(ex.usage, ex.cost_usd) if hasattr(ex, "usage") else {}  # answered, then unusable
                rows.append(
                    base
                    | {"error": provider.redact(str(ex), key)}
                    | billed
                    | score(q, {"error": 1}, [])
                    | {"states_fact": False, "quotes_fact": False}
                )
                continue
            expected = expected_ranges(q, files)
            rows.append(
                base
                # the size of the base: the provider's count of the request this answer sent, cut after its breakpoint
                | ({"base_tokens": sent.last and provider.prefix_tokens(client, sent.last, key)} if level == 0 else {})
                | {
                    "seconds": round(time.monotonic() - started, 3),
                    "snapshot": r["snapshot"],
                    "overlay_bytes": r["overlay_bytes"],
                    "answer": r["answer"],
                    "citations": r["citations"],
                }
                | _billing(r["usage"], r["cost_usd"])
                | score(q, r, expected)
                | {
                    "states_fact": states_fact(r, [fact, *forms]),
                    "quotes_fact": quotes_fact(r, files[e["path"]], e["path"], q["expected"][0]["anchor"], fact),
                }
            )
    check_overlay(rows)
    with (out / "overlay.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return rows


def check_overlay(rows: list[dict]) -> list[str]:
    """Why the run cannot measure cached overlays, if it cannot; marks each later row `overlay_measured`.

    A later row measures an overlay only when level 0 succeeded without an overlay on one snapshot that the provider
    cache holds, and
    the row answered from that snapshot, sent an overlay and read the whole cached base: exactly `base_tokens`, the
    provider's count of a level-0 request cut after its cache breakpoint, schema and reasoning settings included
    (`provider.prefix_tokens`, an upper bound on the tokens up to the breakpoint; the largest when they differ). A read
    of only part of the prefix is no answer from the base. The base is known only when a level-0 request read or wrote
    exactly that many tokens (cached plus written, `provider.whole_prefix`); the usage alone cannot show it, since the
    same counters come from a whole prefix or a shorter cached span, so otherwise the base is unknown. Usage above the
    count contradicts it: at level 0 (a row whose own count failed is checked against the others' count, the same
    snapshot rendering the same base) the base is then unknown, and a later row whose cached plus written tokens exceed
    it is not measured (its one breakpoint closes the base, so it can neither read nor write past it)."""
    level0 = [r for r in rows if r["level"] == 0]
    ok0 = [r for r in level0 if "error" not in r]
    known = [r["base_tokens"] for r in ok0 if r.get("base_tokens") is not None]

    def count(r: dict) -> int | None:
        """A level-0 row's count, else (its count failed) the largest of the others: one snapshot, one rendered base."""
        return r["base_tokens"] if r.get("base_tokens") is not None else max(known, default=None)

    problems = []
    if not level0 or len(ok0) < len(level0):
        problems.append("a level-0 request failed, so there is no measured base")
    if len({r["snapshot"] for r in ok0}) > 1:
        problems.append("level 0 answered from several snapshots")
    if any(r["overlay_bytes"] for r in ok0):
        problems.append(
            "level 0 answered with an overlay, so the corpus changed after the base snapshot was taken and the edited "
            "levels would not be measured against that base"
        )
    if any("tokens" not in r for r in ok0):
        problems.append("a level-0 response carried no usage, so its cache effect is unknown")
    elif ok0 and not any(r["tokens"]["cached"] or r["tokens"]["written"] for r in ok0):
        problems.append(
            "level 0 neither wrote nor read the provider cache (is the corpus below the provider's cache minimum?)"
        )
    elif ok0 and any(count(r) is not None and r["tokens"]["cached"] + r["tokens"]["written"] > count(r) for r in ok0):
        problems.append(
            "a level-0 request read or wrote more tokens than the provider counts in it up to its cache breakpoint, "
            "which is at least the size of the base: the usage contradicts the count, so the size of the base is "
            "unknown"
        )
    elif ok0 and not any(provider.whole_prefix(r["tokens"]["cached"], r["tokens"]["written"], count(r)) for r in ok0):
        problems.append(
            "no level-0 request read or wrote as many tokens as the provider counts in it up to its cache breakpoint "
            "(or the count failed), so whether the whole base was cached is unknown"
        )
    base = None if problems or not ok0 else ok0[0]["snapshot"]
    cover = max(known) if base else 0
    for r in rows:
        if r["level"] == 0:
            continue
        why = []
        if "error" in r:
            why.append("the request failed")
        elif base is None:
            why.append("no cached level-0 base")
        else:
            if r["snapshot"] != base:
                why.append("answered from another snapshot than the level-0 base")
            if not r["overlay_bytes"]:
                why.append("no overlay was sent")
            if "tokens" not in r:
                why.append("the response carried no usage, so its cache read is unknown")
            elif not r["tokens"]["cached"]:
                why.append("nothing was read from the provider cache")
            elif (seen := r["tokens"]["cached"] + r["tokens"]["written"]) > cover:
                # the request's one breakpoint closes the base, so nothing past it is read from or written to the cache
                why.append(
                    f"it read {r['tokens']['cached']:,} cached tokens and wrote {r['tokens']['written']:,}, "
                    f"{seen:,} in all, more than the {cover:,} the provider counts up to the base's cache breakpoint: "
                    "the usage contradicts the count, so what it read is unknown"
                )
            elif r["tokens"]["cached"] < cover:
                why.append(
                    f"only part of the cached base was read ({r['tokens']['cached']:,} of the {cover:,} tokens the "
                    "provider counts up to its cache breakpoint)"
                )
        r["overlay_measured"] = not why
        r.pop("not_measured", None)
        if why:
            r["not_measured"] = "; ".join(why)
    return problems


# --- report ------------------------------------------------------------------------------------------------------


def _pct(xs: list[bool]) -> str:
    return f"{100 * sum(xs) / len(xs):.0f}%" if xs else "n/a"


TOKEN_COLUMNS = ("uncached", "cached", "written", "output", "embedding")


def summary(rows: list[dict], systems: list[str]) -> list[dict]:
    """Accuracy over every row (a failed row is wrong); time over the rows that succeeded; tokens and cost over the
    usage every row is known to have billed (a failed row's too: a malformed answer's request, the naive baseline's
    embeddings). Dollars and token counts are summed separately over the rows that know them: `cost_partial` /
    `tokens_partial` say that some row's dollars / token counts are unknown (a failed request, a response without
    usage, a reply without a price), so the sum is a known subtotal."""
    out = []
    for system in systems:
        rs = [r for r in rows if r["system"] == system]
        ok = [r for r in rs if "error" not in r]
        costs = [r["cost_usd"] for r in rs if r.get("cost_usd") is not None]  # a row whose cost is unknown has none
        out.append(
            {
                "system": LABELS.get(system, system),
                "questions": len(rs),
                "errors": len(rs) - len(ok),
                **{
                    f"{g}_{m}": _pct([r[g][m] for r in rs])
                    for g in ("original", "adjudicated")
                    for m in ("file_hit", "line_overlap")
                },
                "median_seconds": statistics.median(r["seconds"] for r in ok) if ok else None,
                "tokens": {k: sum(r.get("tokens", {}).get(k, 0) for r in rs) for k in TOKEN_COLUMNS},
                "tokens_partial": any(not r.get("tokens_complete") for r in rs),
                "cost_usd": round(sum(costs), 6) if costs else None,
                "cost_partial": any(not r.get("cost_complete") for r in rs),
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
            "Embedding model": provider.EMBEDDING_MODEL,
        },
    )
    text += (
        "## Accuracy and cost\n\nEvery metric twice: against the original golden set and the adjudicated one. "
        "A failed row counts as wrong; time covers only the rows that succeeded, tokens and cost what every row is "
        "known to have billed, a failed row's too: the usage of a request whose answer was unusable and the "
        "embeddings of a naive-baseline row. Dollars and token counts are read and summed separately: `known "
        "subtotal` in the cost column when some row's dollar amount is unknown (a failed request, a response without "
        "usage, a model or reply without a price), `tokens only` when no row has one; the token-counts column says "
        "`known subtotal` when some row's usage is unknown. The naive baseline's cost includes its embeddings: the "
        "index is embedded once, within its first question, and counted there even when that question fails.\n\n"
    )
    text += "| system | questions | errors | file hit (orig / adj) | lines overlap (orig / adj) | median s | "
    text += "uncached | cached | written | output | embedding | token counts | cost $ |\n"
    text += "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    for t in table:
        tok = t["tokens"]
        cost = "tokens only" if t["cost_usd"] is None else f"{t['cost_usd']:.4f}"
        cost += " (known subtotal)" if t["cost_partial"] and t["cost_usd"] is not None else ""
        median = "n/a" if t["median_seconds"] is None else t["median_seconds"]
        text += (
            f"| {t['system']} | {t['questions']} | {t['errors']} "
            f"| {t['original_file_hit']} / {t['adjudicated_file_hit']} "
            f"| {t['original_line_overlap']} / {t['adjudicated_line_overlap']} | {median} | "
            + " | ".join(f"{tok[k]:,}" for k in TOKEN_COLUMNS)
            + f" | {'known subtotal' if t['tokens_partial'] else 'complete'} | {cost} |\n"
        )
    text += "\n" + chart(table, out / "accuracy.png") + "\n\n"
    verdicts = load_jsonl(out / "adjudication.jsonl") if (out / "adjudication.jsonl").is_file() else []
    outcomes = [v.get("outcome") for v in verdicts]
    judged = [r for r in rows if "judge" in r]
    failed = sum(1 for r in judged if "error" in r["judge"])
    text += (
        f"## Golden-set corrections\n\n{len(judged)} mismatches went to the judge"
        + (f"; {failed} got no verdict (the judge failed), so they correct nothing" if failed else "")
        + f". {len(verdicts)} accepted answers are logged with reasoning in adjudication.jsonl: "
        f"{outcomes.count('changed')} changed the golden set, {outcomes.count('already')} agreed with it as already "
        f"corrected, {outcomes.count('declined')} were declined (the judge also accepted the opposite answerability, "
        "or no citation resolves to lines of the corpus).\n\n"
    )
    if overlay:
        text += (
            "## Overlay degradation (cag-mcp on gpt-6-luna)\n\nChanged % is measured on the selected files of the "
            "copy. Level 0 is the base; a later row counts as measured from the cached base when it answered from the "
            "level-0 snapshot, sent an overlay and read the whole cached base: exactly the tokens the provider "
            "counts in a level-0 request up to its cache breakpoint (answer schema and reasoning settings included), "
            "and wrote nothing beside them, a size known only when a level-0 request read or wrote exactly that many "
            "(cached plus written); usage above that count contradicts it and measures nothing. Every metric of "
            "an edited level counts only those measured rows (`n/a` when there are none); overlay.jsonl keeps every "
            "row. File hit, lines overlap and verified citations show where an answer looked, not which version of "
            "the fact it gives: a quote of text the original and the edited line share, or of an aside added beside "
            "the edit, verifies and overlaps the expected lines. The last two columns score the fact the question "
            "asks about, the original one at level 0 and the edited one above it: an answer that states it and not "
            "the other version, and an answer with a verified quote of it on the expected lines.\n\n"
        )
        if problems := check_overlay(overlay):
            text += "**This run could not measure cached overlays:** " + "; ".join(problems) + ".\n\n"
        text += (
            "| level % | changed % | questions | errors | from cached base + overlay | file hit | lines overlap "
            "| verified citations (mean of per-answer ratios) | states the fact | quotes the fact |\n"
            "|---|---|---|---|---|---|---|---|---|---|\n"
        )
        for level in OVERLAY_LEVELS:
            rs = [r for r in overlay if r["level"] == level]
            # an edited level's metrics come only from its measured rows: the others answered from fresh snapshots
            ms = rs if level == 0 else [r for r in rs if r.get("overlay_measured")]
            ratios = [r["verified_ratio"] for r in ms if r["verified_ratio"] is not None]
            verified = f"{100 * sum(ratios) / len(ratios):.0f}%" if ratios else "n/a"
            changed = rs[0]["changed_percent"] if rs else "n/a"
            measured = "base" if level == 0 else f"{len(ms)}/{len(rs)}"
            text += (
                f"| {level} | {changed} | {len(rs)} | {sum(1 for r in rs if 'error' in r)} | {measured} "
                f"| {_pct([r['file_hit'] for r in ms])} | {_pct([r['line_overlap'] for r in ms])} | {verified} "
                f"| {_pct([r.get('states_fact', False) for r in ms])} "
                f"| {_pct([r.get('quotes_fact', False) for r in ms])} |\n"
            )
    report = out / "REPORT.md"
    report.write_text(text)
    return report


def live_client(key: str, url: str) -> Any:
    """The OpenAI client of a live run: one transport attempt per request (no SDK retries), so the billing a row
    records, or marks unknown, covers the only request it sent."""
    try:
        return provider.make_client("openai", key, url, retries=0)
    except provider.ProviderError as e:
        raise SystemExit(str(e)) from None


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
    out = args.out or HERE / "results" / datetime.now(UTC).strftime("%Y-%m-%d")
    reserved = {(out / name).resolve() for name in ARTIFACTS}  # removed and rewritten by this run
    for flag, path in (("--questions", args.questions), ("--edits", args.edits)):
        if path and path.resolve() in reserved:
            raise SystemExit(f"{flag} {path} is a file this run writes in {out}; move it or choose another --out")
    questions = load_jsonl(args.questions)
    validate_questions(questions)
    edits = load_jsonl(args.edits) if args.edits else []
    include = args.include.split(",")
    if args.dry_run:
        client, claude, key = BenchClient(), fake_claude, ""
    else:
        key = os.environ.get("CAG_MCP_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        url = os.environ.get("CAG_MCP_URL", "https://api.openai.com/v1")
        client, claude = live_client(key, url), real_claude
    if out.resolve().is_relative_to(args.corpus.resolve()):  # the artifacts would become part of the corpus
        raise SystemExit(f"--out {out} is inside the corpus {args.corpus}; choose a directory outside it")
    out.mkdir(parents=True, exist_ok=True)
    for name in ARTIFACTS:  # a reused directory keeps nothing of an earlier run, e.g. its overlay.jsonl or chart
        (out / name).unlink(missing_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        sys_ = Systems(work, copy_corpus(args.corpus, work, include), include, client, claude, key)
        rows = run_questions(sys_, systems, questions, out, claude)
        with (out / "results.jsonl").open("w") as f:  # rewritten with the adjudicated scores
            f.writelines(json.dumps(r, default=str) + "\n" for r in rows)
        overlay = run_overlay(work, args.corpus, include, edits, out, client, key) if edits else []
    report = write_report(out, args.corpus, rows, overlay, systems, args.dry_run)
    print(f"report: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
