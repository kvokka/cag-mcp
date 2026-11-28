"""An offline stand-in for `openai.OpenAI` with a simulated prompt cache. Tests, `--dry-run` and `provider = "fake"`.

It answers by quoting the documentation line that shares the most words with the question.
"""

from __future__ import annotations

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

from cag_mcp.provider import MIN_CACHEABLE_TOKENS, TTL_SECONDS

_FILE_RE = re.compile(r'<file path="([^"]*)"(?: status="[a-z]+")?>\n(.*?)\n</file>', re.S)
_DIFF_RE = re.compile(r'<diff path="([^"]*)">\n(.*?)</diff>', re.S)
_WORD_RE = re.compile(r"[A-Za-z0-9_]{4,}")


def tokens(text: str) -> int:
    return max(1, len(text.encode()) // 4)


class FakeClient:
    """`client.responses.create(**request)` with the request shape of provider.build_request.

    Everything but the last message is cacheable. A request reads the longest live cached entry that is a prefix
    of its cacheable part; an entry is written when the request ends, so parallel cold requests all pay a write.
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
        self.cache: dict[str, float] = {}  # cacheable text -> expiry
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **request: Any) -> Any:
        texts = [item["content"] for item in request["input"]]
        cacheable, last = "".join(texts[:-1]), texts[-1]
        options = request.get("prompt_cache_options", {})
        ttl, prewarm = options.get("ttl", "30m"), options.get("prewarm", False)
        if options.get("mode") == "explicit":  # no explicit breakpoints are ever sent: caching is off
            cacheable, last = "", "".join(texts)
        with self._lock:
            now = self.clock()
            hit = max(
                (k for k, exp in self.cache.items() if exp > now and cacheable.startswith(k)), key=len, default=""
            )
            if hit:
                extend = now + TTL_SECONDS["30m"]
                self.cache[hit] = max(self.cache[hit], extend if not self.read_extends_12h else now + TTL_SECONDS[ttl])
            self.calls.append(request)
        if self.delay:
            time.sleep(self.delay)
        cached = tokens(hit) if hit else 0
        written = 0
        if tokens(cacheable) >= MIN_CACHEABLE_TOKENS and cacheable != hit:
            written = tokens(cacheable) - cached
            with self._lock:
                self.cache[cacheable] = max(self.cache.get(cacheable, 0), self.clock() + TTL_SECONDS[ttl])
        body = {} if prewarm else self._answer(request, texts)
        output_text = json.dumps(body) if body else ""
        usage = ResponseUsage(
            input_tokens=tokens(cacheable) + tokens(last),
            input_tokens_details=InputTokensDetails(
                cached_tokens=cached,
                cache_write_tokens=written,
                cache_write_tokens_details=InputTokensDetailsCacheWriteTokensDetails(
                    ttl_30m_tokens=written if ttl == "30m" else 0, ttl_12h_tokens=written if ttl == "12h" else 0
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
                added = [ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
                files[path] = files.get(path, "") + "\n" + "\n".join(added)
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
