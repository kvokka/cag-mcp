# cag-mcp — product requirements

Status: approved by the owner on 2026-11-28. This file is the source of truth for the first implementation.

## 1. What and why

**cag-mcp** is an MCP server, shipped as a Claude Code plugin, that answers questions about a project's
documentation by Cache-Augmented Generation (CAG): the whole document set is loaded into the context of a cheap
model with a large window and a long-lived prompt cache, and every question is asked against that same cached
prefix. The model replies briefly and points at the files and line ranges that hold the answer; the calling
agent then reads those lines itself.

Why now: cheap models give a ~1M-token window and a prompt cache that lives for hours, so re-reading a whole
doc set per question costs a fraction of a cent. Why not vector search: with CAG the *model* does the search.
Embeddings are tuned to match a question to a similarly worded question, while docs hold answers.

Anthropic models are out of scope for the first version: their cache lives one hour at most.

## 2. Goals and non-goals

Goals

1. One stdio MCP server that serves any project that has a config file; no per-project install.
2. Answers with citations the server has verified against the files on disk.
3. Every question hits one stable cached prefix; conversations never accumulate.
4. Doc edits are served through a small overlay on top of the cached prefix instead of a full re-read, with
   configurable limits after which the prefix is rebuilt.
5. A long-running research harness that measures how the provider cache really behaves, and a benchmark
   harness that compares cag-mcp with the alternatives on a real repository.

Non-goals for this version

- Cache warm-up or keepalive of any kind. It is a research topic (section 11); no warm-up code is written
  until the research has a verdict. The server lives by the provider TTL.
- Providers other than OpenAI. DeepSeek comes later; keep provider specifics in one module, build no plugin
  system for it.
- A background file watcher, a daemon, an HTTP transport.
- Publishing to GitHub, PyPI or a plugin marketplace.

## 3. Provider facts (checked 2026-11-28)

Source: <https://developers.openai.com/api/docs/guides/prompt-caching> and the `gpt-6-luna` model page.

- Default model `gpt-6-luna`: $0.10/M input, $0.01/M cached read, 1,050,000-token window, about 922k max input.
- Responses API, `prompt_cache_options.ttl`: `"30m"` (default) or `"12h"`. It is a *minimum* lifetime. A cache
  write costs 1.25x input for 30m and 2.5x for 12h; a read costs 0.1x.
- `prompt_cache_options.prewarm` prepares the cache without generating output.
- No API reports whether a cache entry exists; entries cannot be cleared by hand.
- `usage.input_tokens_details.cached_tokens` reports reads; `cache_write_tokens` reports writes, split into
  `ttl_30m_tokens` and `ttl_12h_tokens`.
- Minimum cacheable prompt: 1,024 tokens. Caches are not shared across organizations.

Not verified, treat as assumptions and check against the installed `openai` SDK types and the docs:

- that `ttl` and `prewarm` are accepted by `gpt-6-luna` itself (the guide says "GPT-5.6 and later");
- whether a read extends a 12h entry (documented only for 30m);
- a long-prompt surcharge above 272,000 input tokens (third-party trackers only);
- the lowest reasoning effort the model accepts.

## 4. Shape of the project

A Python package managed with `uv` (dev tools through `mise`), using the official `mcp` (2.x) and `openai`
(3.x) SDKs. No community frameworks; the standard library wherever it is enough. `requires-python >= 3.12`.

```
.claude-plugin/plugin.json     plugin manifest
.mcp.json                      starts the server with uv from the plugin root
src/cag_mcp/                   the server
skills/init/SKILL.md           served over MCP (section 9)
skills/ask/SKILL.md
research/cache_ttl/            cache research harness (section 11)
benchmarks/                    benchmark harness (section 12)
tests/
README.md  LICENSE (MIT, "kvokka")  pyproject.toml  uv.lock  t3.json  mise.toml
```

The server speaks MCP revision 2026-07-28 over stdio. The project it serves is `CLAUDE_PROJECT_DIR` when set,
else the working directory, resolved to the git top level when inside a repository. Verify how Claude Code
passes the project directory to a plugin's MCP server and document it.

## 5. Configuration

Precedence, lowest to highest:

1. built-in defaults;
2. user file `~/.config/cag-mcp/config.toml` (honour `XDG_CONFIG_HOME`);
3. project file `.cag-mcp.toml` at the project root;
4. environment variables `CAG_MCP_<KEY>` for every scalar setting.

**Trust rule:** `provider`, `api_key` and `url` are never read from the project file — only from the user file
and the environment. A project file that sets them is an error naming the offending key. Otherwise a cloned
repository could redirect the docs and the key to its own endpoint. This needs a test.

| Key | Default | Meaning |
|---|---|---|
| `provider` | `openai` | only `openai` is implemented |
| `api_key` | — | env `CAG_MCP_API_KEY`, falling back to `OPENAI_API_KEY` |
| `url` | `https://api.openai.com/v1` | API base URL |
| `model` | `gpt-6-luna` | |
| `cache_ttl` | `12h` | `30m` or `12h` |
| `cache_read_extends_ttl` | `false` | how the ledger predicts expiry; research decides the real value |
| `reasoning_effort` | lowest the model accepts | |
| `respect_gitignore` | `true` | |
| `max_input_tokens` | `900000` | larger corpus is an error |
| `long_prompt_tokens` | `272000` | larger corpus is a warning in `status` |
| `state_dir` | `~/.cache/cag-mcp` | honour `XDG_CACHE_HOME` |
| `overlay.enabled` | `true` | |
| `overlay.max_percent` | `10` | overlay size as % of the snapshot; `0` disables this limit |
| `overlay.max_tokens` | `0` | absolute overlay limit; `0` disables this limit |
| `overlay.whole_file_percent` | `50` | a file whose diff exceeds this % of the file is sent whole |
| `corpus.<name>.include` | — | list of glob masks, required |
| `corpus.<name>.exclude` | `[]` | list of glob masks |

A `[corpus.<name>]` table may override any non-credential key for that corpus. A project needs at least one
corpus; the conventional name is `default`. Every key, the precedence and every environment variable are
documented in the README.

With no project file, every tool returns a short hint that names the file and the `init` skill; it does not
fail the server.

## 6. Corpus, snapshots and the overlay

**Selection.** Inside a git repository with `respect_gitignore = true`: tracked files that match `include`
and not `exclude`. With `respect_gitignore = false`, or outside git: files on disk by the same masks. Files
that are not valid UTF-8 are skipped and listed in `status`.

**Prompt layout**, in this order, so that everything before the question can be cached:

1. fixed instructions (answer briefly, cite, the overlay supersedes the snapshot);
2. the snapshot: every file, sorted by path, in a delimiter that carries its path;
3. the overlay, when there is one;
4. the question.

The snapshot is rendered once, stored on disk and sent byte-for-byte from that file; it is never re-rendered
and holds nothing that changes between requests (no timestamps, no absolute paths).

**Snapshots.** State lives in `<state_dir>/<repo-id>/<corpus>/<snapshot-id>/`: the rendered prefix, a manifest
of paths and content hashes, and a ledger. `repo-id` is derived from the git common directory, so all
worktrees of a repository share snapshots; outside git, from the project root. `snapshot-id` is a hash of the
prefix bytes, the model and the instructions, so identical content always means the same snapshot.

**Overlay.** One cumulative difference between a snapshot and the files of the asking checkout, recomputed on
every question — never a chain of successive diffs. Per changed file: a unified diff, or the whole new file
when the diff exceeds `overlay.whole_file_percent` of it; new files whole; deleted files named as deleted.
Changes are detected lazily at question time from the manifest; there is no watcher.

**Which snapshot answers a question:**

1. Consider the snapshots whose cache the ledger predicts to be alive.
2. Take the one with the smallest overlay for this checkout. If that overlay is within both limits, use it.
3. Otherwise — no live snapshot, or every overlay is over a limit, or `overlay.enabled = false` and anything
   changed — build a new snapshot from the files of this checkout and use it with an empty overlay.

Consequences the owner asked for: the base branch moving does not rebuild anything by itself; several
snapshots may coexist for branches on different bases; a snapshot is never replaced, its provider cache simply
expires. Local snapshot directories unused for 7 days are removed.

**Token counts.** No tokenizer dependency. Estimate from UTF-8 bytes with a ratio that starts at 4 bytes per
token and is replaced by the real ratio from `usage` after the first request of a snapshot.

## 7. The cache ledger

Per snapshot: creation time, last cache write, last cache read, TTL, token counts, cumulative tokens by kind
(uncached, cached read, cache write, output). After every request the ledger is updated from `usage`.

- Predicted alive: `now < last_write + ttl`, or measured from the later of last write and last read when
  `cache_read_extends_ttl` is true.
- Every request records whether the prediction matched what `usage` reported (predicted alive but nothing
  read; predicted dead but read). `status` shows the counts. This is the only form of "is the cache dead"
  detection in this version.
- A cold write of a snapshot is serialized with a file lock, so parallel questions wait for one write instead
  of each paying for it.

## 8. Tools

**`ask(question, corpus = "default")`** — one Responses API call with a JSON-schema structured output: a brief
answer, whether the docs answer the question at all, and citations as `{path, quote}` where `quote` is a short
verbatim excerpt. The server resolves each quote in the *current* file on disk (whitespace-normalized match)
to a line range. The tool returns the answer and the citations as `path:start-end`; a quote that cannot be
found is returned marked unverified and without lines, never dropped silently and never given invented lines.
Nothing from one question is carried into the next.

**`status(corpus?)`** — per corpus: file and token counts, the snapshot in use, its age and predicted cache
state, overlay size against both limits, last request's cached and written tokens, cumulative tokens and an
estimated cost (built-in prices for `gpt-6-luna` and `gpt-6.1-terra`, overridable in config; tokens only for
other models), skipped files and warnings.

**`rebuild(corpus = "default")`** — build a new snapshot from this checkout now.

Provider and configuration errors come back as readable tool errors that never contain the key.

## 9. Skills over MCP

Two skills, each a single `SKILL.md` kept in `skills/` and served through the MCP Skills extension
(`io.modelcontextprotocol/skills`, SEP-2640; supported by Claude Code >= 2.1.331):

- `init` — create `.cag-mcp.toml` for a project: propose masks, show the estimated token count, explain the
  limits.
- `ask` — when to ask cag-mcp instead of searching files, how to phrase a question, how to treat an
  unverified citation.

If the installed `mcp` SDK does not ship the extension, expose the same files as ordinary plugin skills and
say so plainly in the README. One copy of each skill either way.

## 10. README

In English. Covers: the idea and how it differs from vector search; how it works, with a text diagram of
files → snapshot → cache → question → citations; installation as a Claude Code plugin; the full configuration
reference (section 5); tools and skills; how snapshots and the overlay behave with worktrees; what data is
sent to the provider and for how long it is retained; cache behaviour, with warm-up marked as under research;
a benchmarks section that says results are pending. **No invented numbers anywhere**, and no reference to
an image that is not in the repository.

## 11. Cache research harness

`research/cache_ttl/` — a script run with `uv` that performs the experiment below over about 26 hours and
writes raw JSONL plus a `REPORT.md`.

Requirements: each time point is measured on its own prefix made unique by a salt at the very start, because
a read may itself change the lifetime; the schedule is persisted so the process can be restarted and resumes
where it was; every record carries the planned and the actual UTC time; a `--max-usd` guard stops the run
before the estimate exceeds it (default 10); `--smoke` makes one small write and read and reports whether
`ttl`, `prewarm` and the `usage` fields behave as section 3 says; `--dry-run` runs the whole schedule against
a fake client in seconds.

| Id | Scenario |
|---|---|
| S1 | Lifetime without reads: write, one read after 0.5 / 1 / 3 / 6 / 11 / 12.5 / 14 / 18 / 24 h; prefix sizes 5k, 55k and 220k tokens |
| S2 | Does a read extend a 12h entry: write, read at 11 h, then at 13 h and 23 h |
| S3 | Canary: write a 5k prefix, then the same 5k plus 50k; at time T ask against the short prefix and at once against the long one — do they agree? Second arm: does the short request extend the long entry? |
| S4 | The same as S3 when the long prefix was written in one piece and the short one never on its own |
| S5 | `prewarm`: does it live as long as a normal write; what it costs and does on a live entry |
| S6 | Tail: prefix plus overlay — is the prefix billed again as a write |
| S7 | Parallel cold start: 5 requests at once — how many writes are billed |
| S8 | Controls: the 30m tier, and the bill above 272k input tokens |

The report states, per scenario, what was measured and what it implies for warm-up, with the date and time of
the run in UTC and the versions listed in section 12.

## 12. Benchmark harness

`benchmarks/` — scripts run with `uv` against a corpus directory and a questions file (JSONL: id, type,
question, expected files with anchors). Question types: direct lookup, paraphrased, answer spread over several
files, not answered by the docs. The corpus is never modified in place.

Systems compared:

1. cag-mcp on `gpt-6-luna` and on `gpt-6.1-terra`;
2. a deliberately naive vector baseline: OpenAI embeddings, brute-force cosine, top-k chunks to the same
   answering model. It lives only under `benchmarks/` and is labelled naive in every table;
3. the answering model with the full corpus and no cache;
4. a grep agent: `claude -p` with read-only tools in the corpus directory, on Haiku 5.5 and on Sonnet 5.5.

Per system and question: was an expected file cited, do the cited lines overlap the expected ones, time to
answer, tokens by kind, cost.

Golden-set adjudication: the author of the questions can be wrong or incomplete. Every mismatch goes to a
judge (`claude -p` on Opus 5.5) that reads the cited lines and decides whether the answer is right. Every
correction of the golden set is logged with its reasoning, and every metric is reported twice: against the
original golden set and against the adjudicated one.

Overlay degradation: on a temporary copy of the corpus, apply scripted edits amounting to 0 / 5 / 10 / 25 /
50% of its volume, ask questions about the changed facts, and report accuracy and citation verification per
level. This is what justifies the default of `overlay.max_percent`.

Results go to `benchmarks/results/<date>/` as raw JSONL plus `REPORT.md` and a PNG chart. The report header is
generated, not typed: date and time in UTC, the commit of cag-mcp, the commit of the corpus repository, model
ids, and the versions of `openai`, `mcp`, Python, uv and Claude Code.

## 13. Delivery

**M1 — this implementation run. No API key, no network in tests.**

Everything in sections 4–12 as working code: the server, the plugin files, both skills, the README, the
research harness and the benchmark harness, all exercised against a fake provider client. Add `t3.json` with
a script named `ci` that runs exactly:

```
uv run --frozen ruff check . && uv run --frozen ruff format --check . && uv run --frozen pytest -q
```

Tests required: configuration precedence and the trust rule; corpus selection (git, no git, gitignore off,
exclude); the prefix is byte-identical across runs; overlay contents (diff, whole file, new, deleted) and both
limits; snapshot choice (smallest overlay, dead cache gives a fresh snapshot, over the limit gives a new one,
worktrees share a repo-id); quote-to-lines resolution including the unverified case; ledger updates from
`usage`; the cold-write lock; `ask`, `status` and `rebuild` end to end through an in-process MCP client; the
research harness in `--dry-run`; the benchmark harness on a small fixture corpus with fixture questions.

M1 is done when the CI command passes, the server starts under `uv` and lists its tools and skills to an MCP
client, and the README matches what the code does.

**M2 — the owner, afterwards, with a key and wall-clock time. Not part of M1.**

The smoke check and the 26-hour research run; the question set for `~/proj/work/loop-manager` (117 Markdown
files, about 220k tokens) and its review; the benchmark runs and reports; the README banner; the decision on
warm-up. Budget: 100 USD of OpenAI usage in total, of which 10 for the research.

## 14. Risks

- The provider facts marked unverified in section 3 may be wrong; all OpenAI specifics therefore sit in one
  module, and `--smoke` is the first thing run in M2.
- The Skills extension is in beta in both the SDK and Claude Code; section 9 names the fallback.
- A snapshot built from a checkout with unfinished edits becomes a base that others diff against. It stays
  correct, at the price of a slightly larger overlay.
