"""An offline stand-in for `openai.OpenAI` with a simulated prompt cache. Tests, `--dry-run` and `provider = "fake"`.

It answers by quoting the documentation line that shares the most words with the question.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from openai.types.responses.response_usage import (
    InputTokensDetails,
    InputTokensDetailsCacheWriteTokensDetails,
    OutputTokensDetails,
    ResponseUsage,
)

from cag_mcp.provider import MIN_CACHEABLE_TOKENS, TTL_SECONDS, blocks_of

_FILE_RE = re.compile(r'<file path="([^"]*)"(?: status="[a-z]+")?>\n(.*?)\n</file>', re.S)
_DIFF_RE = re.compile(r'<diff path="([^"]*)">\n(.*?)</diff>', re.S)
_DELETED_RE = re.compile(r'<deleted path="([^"]*)"/>')
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")


def _patch(old: str, diff: str) -> str:
    """Apply a unified diff of the overlay to the snapshot's text of the file."""
    src, out, pos, in_hunk = old.splitlines(), [], 0, False
    for line in diff.splitlines():
        if m := _HUNK_RE.match(line):
            start = int(m[1]) - (m[2] != "0")  # an empty old side (`-a,0`) inserts after line a
            out, pos, in_hunk = out + src[pos:start], start, True
        elif in_hunk and line[:1] in (" ", "-"):
            pos += 1
            out += [line[1:]] if line[0] == " " else []
        elif in_hunk and line[:1] == "+":
            out.append(line[1:])
    return "\n".join(out + src[pos:])


_WORD_RE = re.compile(r"[A-Za-z0-9_]{4,}")


def tokens(text: str) -> int:
    return max(1, len(text.encode()) // 4)


class FakeClient:
    """`client.responses.create(**request)` with the request shape of provider.build_request.

    The cache follows the wire format: a request's cache boundaries are its content blocks that carry a
    `prompt_cache_breakpoint`, plus, unless `prompt_cache_options.mode` is `explicit`, an implicit one after the
    whole input. Entries are keyed by model, `prompt_cache_key` and the exact text up to a boundary; a request
    reads the longest live entry that ends at one of its own boundaries and writes the boundaries of at least
    MIN_CACHEABLE_TOKENS after that. An entry is written when the request ends, so parallel cold requests all pay.
    """

    def __init__(
        self,
        clock: Callable[[], float] = time.time,
        delay: float = 0.0,
        answer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        read_extends_12h: bool = False,
    ):
        self.clock = clock
        self.delay = delay
        self.answer = answer
        self.read_extends_12h = read_extends_12h
        # (model, key, sha256 of the text) -> (expiry, ttl)
        self.cache: dict[tuple[str, str | None, str], tuple[float, str]] = {}
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.responses = SimpleNamespace(create=self._create, input_tokens=SimpleNamespace(count=self._count))

    def dump(self) -> list[list[Any]]:
        """The cache as JSON rows, for `load` in a later process."""
        with self._lock:
            return [[*key, exp, ttl] for key, (exp, ttl) in self.cache.items()]

    def load(self, rows: list[list[Any]]) -> None:
        with self._lock:
            self.cache = {(m, k, d): (exp, ttl) for m, k, d, exp, ttl in rows}

    @staticmethod
    def boundaries(request: dict[str, Any]) -> list[tuple[str, str]]:
        """(text up to the boundary, its ttl) for every cache boundary of the request, shortest first."""
        options = request.get("prompt_cache_options", {})
        request_ttl = options.get("ttl", "30m")
        out, text = [], ""
        for block in blocks_of(request):
            text += block["text"]
            if bp := block.get("prompt_cache_breakpoint"):
                out.append((text, bp.get("ttl", request_ttl)))
        if options.get("mode") != "explicit":
            out = out[-3:] + ([(text, request_ttl)] if not out or out[-1][0] != text else [])
        return out[-4:]

    def _count(self, **request: Any) -> Any:
        """`responses.input_tokens.count`: the tokens of the input, counted as `_create` counts its cacheable text."""
        text = "".join(b["text"] for b in blocks_of(request))
        return SimpleNamespace(object="response.input_tokens", input_tokens=tokens(text))

    def _create(self, **request: Any) -> Any:
        texts = [b["text"] for b in blocks_of(request)]
        full = "".join(texts)
        options = request.get("prompt_cache_options", {})
        prewarm = options.get("prewarm", False)
        scope = (request["model"], request.get("prompt_cache_key"))

        def key(text: str) -> tuple[str, str | None, str]:
            return (*scope, hashlib.sha256(text.encode()).hexdigest())

        bounds = self.boundaries(request)
        with self._lock:
            now = self.clock()
            hits = [(t, ttl) for t, ttl in bounds if self.cache.get(key(t), (0, ""))[0] > now]
            hit = hits[-1][0] if hits else ""
            if hit:
                exp, entry_ttl = self.cache[key(hit)]
                extend = TTL_SECONDS[entry_ttl] if (entry_ttl == "30m" or self.read_extends_12h) else 0
                self.cache[key(hit)] = (max(exp, now + extend), entry_ttl)
            self.calls.append(request)
        if self.delay:
            time.sleep(self.delay)
        cached = tokens(hit) if hit else 0
        head = bounds[-1][0] if bounds else full
        to_write = [(t, ttl) for t, ttl in bounds if len(t) > len(hit) and tokens(t) >= MIN_CACHEABLE_TOKENS]
        written = {"30m": 0, "12h": 0}
        done = cached
        with self._lock:
            for t, ttl in to_write:
                written[ttl] += tokens(t) - done
                done = tokens(t)
                old = self.cache.get(key(t), (0, ttl))[0]
                self.cache[key(t)] = (max(old, self.clock() + TTL_SECONDS[ttl]), ttl)
        body = {} if prewarm else self._answer(request, texts)
        output_text = json.dumps(body) if body else ""
        usage = ResponseUsage(
            # the cacheable text and the rest are counted apart, so the tail's tokens do not depend on the prefix
            input_tokens=max(tokens(head) + (tokens(full[len(head) :]) if len(full) > len(head) else 0), done),
            input_tokens_details=InputTokensDetails(
                cached_tokens=cached,
                cache_write_tokens=written["30m"] + written["12h"],
                cache_write_tokens_details=InputTokensDetailsCacheWriteTokensDetails(
                    ttl_30m_tokens=written["30m"], ttl_12h_tokens=written["12h"]
                ),
            ),
            output_tokens=0 if prewarm else tokens(output_text),
            output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
            total_tokens=0,
        )
        return SimpleNamespace(id=f"resp_fake_{len(self.calls)}", output_text=output_text, usage=usage)

    def _answer(self, request: dict[str, Any], texts: list[str]) -> dict[str, Any]:
        if self.answer:
            return self.answer(request)
        question = texts[-1]
        words = {w.lower() for w in _WORD_RE.findall(question)}
        files: dict[str, str] = {}
        for text in texts[:-1]:
            files.update(dict(_FILE_RE.findall(text)))  # overlay blocks come later and win
            for path, diff in _DIFF_RE.findall(text):
                files[path] = _patch(files.get(path, ""), diff)
            for path in _DELETED_RE.findall(text):
                files.pop(path, None)
        best, best_score = None, 0
        for path, body in files.items():
            for line in body.splitlines():
                score = len(words & {w.lower() for w in _WORD_RE.findall(line)})
                if score > best_score:
                    best, best_score = (path, line.strip()), score
        if best is None:
            return {"answer": "The documentation does not answer this.", "answered": False, "citations": []}
        return {
            "answer": f"See {best[0]}: {best[1]}",
            "answered": True,
            "citations": [{"path": best[0], "quote": best[1]}],
        }
