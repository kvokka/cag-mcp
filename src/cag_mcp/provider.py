"""Everything specific to the OpenAI Responses API lives here: request shape, usage fields, prices, errors.

Facts are from the installed `openai` SDK types (`ResponseCreateParams`, `PromptCacheOptions`, `ResponseUsage`)
and the provider documentation; README.md lists which of them could not be confirmed without a live call.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import openai

# USD per 1M tokens, from the model pages at developers.openai.com (checked 2026-11-28).
PRICES: dict[str, dict[str, float]] = {
    "gpt-6-luna": {"input": 0.10, "cached_input": 0.01, "output": 0.50},
    "gpt-6.1-terra": {"input": 1.00, "cached_input": 0.05, "output": 5.00},
}
# Both model pages list reasoning efforts `none, low, medium (default), high, xhigh, max`.
LOWEST_REASONING_EFFORT: dict[str, str] = {"gpt-6-luna": "none", "gpt-6.1-terra": "none"}
# A cache write is billed instead of ordinary input at this multiple of the input price (prompt-caching guide).
WRITE_MULTIPLIER = {"30m": 1.25, "12h": 2.5}
TTL_SECONDS = {"30m": 30 * 60, "12h": 12 * 3600}
# Both model pages: a request with more than 272,000 input tokens is billed 2x for input (cached and written
# included) and 1.5x for output, for the whole request.
LONG_PROMPT_THRESHOLD = 272_000
LONG_PROMPT_MULTIPLIERS = (2.0, 1.5)
MIN_CACHEABLE_TOKENS = 1024
EMBEDDING_MODEL = "text-embedding-3-small"
# USD per 1M tokens, from the text-embedding-3-small model page (checked 2026-11-28).
EMBEDDING_PRICES = {"text-embedding-3-small": 0.02}

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answer", "answered", "citations"],
    "properties": {
        "answer": {"type": "string", "description": "A brief answer, a few sentences at most."},
        "answered": {"type": "boolean", "description": "Whether the documentation answers the question."},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["path", "quote"],
                "properties": {
                    "path": {"type": "string"},
                    "quote": {"type": "string", "description": "A short verbatim excerpt of the file."},
                },
            },
        },
    },
}


class ProviderError(Exception):
    def __init__(self, message: str = "", unbilled: bool = False):
        super().__init__(message)
        self.unbilled = unbilled  # the provider answered with a refusal (4xx): no sign the request was billed


@dataclass(frozen=True)
class Usage:
    input: int = 0
    cached: int = 0  # billed cache reads
    written: int = 0  # cache writes, billed instead of ordinary input
    written_30m: int = 0
    written_12h: int = 0
    output: int = 0

    @property
    def uncached(self) -> int:  # the prompt-caching guide: uncached input = input - cached - written
        return max(self.input - self.cached - self.written, 0)


def reasoning_effort(model: str, configured: str | None) -> str | None:
    return configured or LOWEST_REASONING_EFFORT.get(model)


def make_client(provider: str, api_key: str | None, url: str, retries: int = 2) -> Any:
    if provider == "fake":
        from cag_mcp.fake import FakeClient

        return FakeClient()
    if not api_key:
        raise ProviderError("no API key: set CAG_MCP_API_KEY or OPENAI_API_KEY, or api_key in the user config file")
    return openai.OpenAI(api_key=api_key, base_url=url, max_retries=retries)


def build_request(
    *,
    model: str,
    prefix: str | list[str],
    tail: list[str],
    ttl: str,
    effort: str | None,
    cache_key: str | None = None,
    prewarm: bool = False,
    structured: bool = True,
    cache: bool = True,
) -> dict[str, Any]:
    """The prefix goes first, unchanged; each `tail` part (overlay, question) is a later user message.

    Caching is explicit (`prompt_cache_options.mode`): every prefix part is a content block that ends with a
    `prompt_cache_breakpoint`, so the cache boundary is the end of the prefix and never moves into the tail.
    The implicit breakpoint would sit after the latest message, the question. `cache=False` sends no breakpoint,
    which disables prompt caching.
    """
    parts = [prefix] if isinstance(prefix, str) else prefix
    blocks = [
        {"type": "input_text", "text": part} | ({"prompt_cache_breakpoint": {"mode": "explicit"}} if cache else {})
        for part in parts
    ]
    request: dict[str, Any] = {
        "model": model,
        "input": [{"role": "developer", "content": blocks}] + [{"role": "user", "content": t} for t in tail],
        "prompt_cache_options": {"mode": "explicit", "ttl": ttl} if cache else {"mode": "explicit"},
        "store": False,
    }
    if prewarm:
        request["prompt_cache_options"]["prewarm"] = True
    if cache_key:
        request["prompt_cache_key"] = cache_key
    if effort:
        request["reasoning"] = {"effort": effort}
    if structured:
        request["text"] = {
            "format": {"type": "json_schema", "name": "cag_answer", "strict": True, "schema": ANSWER_SCHEMA}
        }
    return request


def blocks_of(request: dict[str, Any]) -> list[dict[str, Any]]:
    """Every input item as content blocks, in order: `{"type": "input_text", "text": ...}`."""
    out = []
    for item in request["input"]:
        content = item["content"]
        out += [{"type": "input_text", "text": content}] if isinstance(content, str) else content
    return out


def request_bytes(request: dict[str, Any]) -> int:
    return sum(len(b["text"].encode()) for b in blocks_of(request))


def prefix_tokens(client: Any, request: dict[str, Any], api_key: str | None = None) -> int | None:
    """The provider's input token count (`responses.input_tokens.count`, which bills nothing) of `request` itself cut
    after its last cache breakpoint: the same model, input items up to and including the last block that carries a
    `prompt_cache_breakpoint`, and the settings that render before it or rewrite it (`text` with an answer schema,
    `reasoning`, `instructions`, `tools`). The prefix is rendered alike in both, so this is at least the number of
    tokens up to that breakpoint, and a request that read and wrote this many tokens covered everything up to it; any
    framing the provider counts after the breakpoint only makes the bound unreachable. None when the request has no
    breakpoint or the count fails: the size is then unknown."""
    marks = [
        (i, j)
        for i, item in enumerate(request["input"])
        if isinstance(item["content"], list)
        for j, block in enumerate(item["content"])
        if block.get("prompt_cache_breakpoint")
    ]
    if not marks:
        return None
    i, j = marks[-1]
    head = request["input"][:i] + [request["input"][i] | {"content": request["input"][i]["content"][: j + 1]}]
    settings = {k: request[k] for k in ("text", "reasoning", "instructions", "tools") if k in request}
    try:
        return client.responses.input_tokens.count(model=request["model"], input=head, **settings).input_tokens
    except openai.OpenAIError:
        return None


def whole_prefix(cached: int, written: int, count: int | None) -> bool | None:
    """Whether a request that read `cached` and wrote `written` tokens covered everything up to its last breakpoint,
    by `count`, its `prefix_tokens`: True when they cover exactly the count, False when fewer. None when this is
    undecided: no count, or usage above it. The count is at least the size of the prefix, so a request that covered
    more contradicts it, and neither number can then be trusted as the size of the prefix."""
    if count is None or cached + written > count:
        return None
    return cached + written == count


def redact(message: str, *secrets: str | None) -> str:
    for secret in secrets:
        if secret:
            message = message.replace(secret, "[redacted]")
    return re.sub(r"sk-[A-Za-z0-9_\-*]{6,}", "[redacted]", message)


def create(client: Any, request: dict[str, Any], api_key: str | None = None) -> Any:
    """One Responses API call; provider failures become a ProviderError that never contains the key."""
    try:
        return client.responses.create(**request)
    except openai.APIStatusError as e:
        message = redact(f"provider error {e.status_code}: {e.message}", api_key)
        raise ProviderError(message, unbilled=e.status_code < 500) from None
    except openai.APIConnectionError as e:
        raise ProviderError(redact(f"cannot reach the provider: {e}", api_key)) from None
    except openai.OpenAIError as e:
        raise ProviderError(redact(f"provider error: {e}", api_key)) from None


def usage_known(response: Any) -> bool:
    """False for a response without usage: what it billed is unknown, not zero."""
    return getattr(response, "usage", None) is not None


def usage_of(response: Any) -> Usage:
    u = getattr(response, "usage", None)
    if u is None:
        return Usage()
    details = u.input_tokens_details
    writes = details.cache_write_tokens_details
    return Usage(
        input=u.input_tokens,
        cached=details.cached_tokens or 0,
        written=details.cache_write_tokens or 0,
        written_30m=writes.ttl_30m_tokens if writes else 0,
        written_12h=writes.ttl_12h_tokens if writes else 0,
        output=u.output_tokens,
    )


def embed(client: Any, texts: list[str], model: str = EMBEDDING_MODEL, api_key: str | None = None) -> tuple:
    """One Embeddings API call: (vectors in input order, billed input tokens)."""
    try:
        r = client.embeddings.create(model=model, input=texts)
    except openai.OpenAIError as e:
        raise ProviderError(redact(f"provider error: {e}", api_key)) from None
    return [d.embedding for d in r.data], r.usage.prompt_tokens


def embedding_cost_usd(tokens: int, model: str = EMBEDDING_MODEL) -> float | None:
    price = EMBEDDING_PRICES.get(model)
    return None if price is None else tokens * price / 1_000_000


def parse_answer(response: Any) -> dict[str, Any]:
    try:
        data = json.loads(response.output_text)
    except (TypeError, ValueError):
        raise ProviderError("the model returned no valid JSON answer") from None
    citations = data.get("citations") if isinstance(data, dict) else None
    if not (
        isinstance(data, dict)
        and isinstance(data.get("answer"), str)
        and isinstance(data.get("answered"), bool)
        and isinstance(citations, list)
        and all(
            isinstance(c, dict) and isinstance(c.get("path"), str) and isinstance(c.get("quote"), str)
            for c in citations
        )
    ):  # a schema violation is the provider's failure, raised as one so a caller keeps the request's billing
        raise ProviderError("the model returned an answer that does not match the schema")
    return {
        "answer": data["answer"],
        "answered": data["answered"],
        "citations": [{"path": c["path"], "quote": c["quote"]} for c in citations],
    }


def prices_for(model: str, overrides: dict[str, dict[str, float]] | None = None) -> dict[str, float] | None:
    table = dict(PRICES.get(model, {})) | dict((overrides or {}).get(model, {}))
    return table if {"input", "cached_input", "output"} <= table.keys() else None


def is_long(input_tokens: int) -> bool:
    return input_tokens > LONG_PROMPT_THRESHOLD


def cost_usd(
    usage: Usage, prices: dict[str, float] | None, default_ttl: str = "12h", long: bool | None = None
) -> float | None:
    """Estimated cost of one request; None when the model has no known prices.

    `long` is the price tier; by default it follows `usage.input`. Pass it when `usage` sums several requests.
    """
    if prices is None:
        return None
    long = is_long(usage.input) if long is None else long
    input_x, output_x = LONG_PROMPT_MULTIPLIERS if long else (1.0, 1.0)
    split = usage.written_30m + usage.written_12h
    unsplit = max(usage.written - split, 0)  # writes without the per-TTL split: bill at the configured TTL
    write_units = (
        usage.written_30m * WRITE_MULTIPLIER["30m"]
        + usage.written_12h * WRITE_MULTIPLIER["12h"]
        + unsplit * WRITE_MULTIPLIER[default_ttl]
    )
    return (
        input_x * ((usage.uncached + write_units) * prices["input"] + usage.cached * prices["cached_input"])
        + output_x * usage.output * prices["output"]
    ) / 1_000_000
