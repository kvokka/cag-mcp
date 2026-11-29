# TODO: agreed follow-ups

Work agreed with the owner on 2026-11-29, on hold while the project is blocked (see
[README → Status](../README.md#status-blocked-on-openai-subscription-caching)). Do these, then delete this file and
its link in the README.

## 1. Subscription mode through Codex (default)

- New setting `auth = "oauth" | "apikey"`, default `oauth`, env `CAG_MCP_AUTH`. Like `provider`, `api_key` and `url`
  it is never read from the project file (trust rule, with a test). In `oauth` mode `api_key` and `url` are ignored.
- `oauth` drives an already logged-in Codex (`codex app-server`, one long-lived child process started lazily). If
  Codex is not logged in, return a readable tool error that names `codex login`.
- Strip Codex down to "answer from the prompt": `sandbox: read-only`, `approvalPolicy: never`, an empty temp
  directory as `cwd`, shell / apply_patch / view_image / image_generation / web search / plugins / skills / user MCP
  servers off through the thread `config`; decline any approval request.
- The snapshot goes into `baseInstructions` (`developerInstructions` lands after Codex's own base prompt and adds
  ~3.5k tokens); overlay and question are the turn input; the answer comes back through `outputSchema`.
- Cache affinity on the subscription backend follows the `session-id` header, which Codex sets to the thread id.
  Measured: a new thread per question misses the prefix. Use one persistent root thread per snapshot (one warm-up
  turn, otherwise `thread/fork` fails with "no rollout found"), then an ephemeral `thread/fork` per question
  (~99% cached, parallel-safe). Fallback: one thread with `thread/revert` between questions (serial only).
- Ledger in `oauth` mode: `cache_write_tokens` is always 0 there, so expiry and cost cannot be computed from
  writes; use the measured default lifetime, and show "subscription" instead of dollars in `status`.
- Lowest reasoning effort Codex offers for `gpt-6-luna` is `low` (the API offers `none`).
- Codex caps `gpt-6-luna` at a 272k context window by default (`max_context_window` 872k). There is no environment
  variable for it; document `model_context_window = 872000` in `~/.codex/config.toml`. The code sets nothing.
- `--smoke` gains an `oauth` check: cache reuse across two forks of one root.

## 2. README and docs

- README becomes short (English): what the project is, how it works (the text diagram), install (marketplace,
  `codex login`, the API-key alternative in a sentence), how to get an answer (`init` skill, then a question,
  then citations), links to `docs/`.
- Move the rest into `docs/configuration.md` (every key and env variable), `docs/internals.md` (snapshots,
  overlay, worktrees, ledger), `docs/providers.md` (`oauth` / `apikey`, confirmed and unconfirmed provider facts,
  what is sent and retained), `docs/research.md`, `docs/benchmarks.md`.
- Update `PRD.md` to match all of the above.

## 3. Benchmark against Voyage instead of OpenAI embeddings

- Replace `text-embedding-3-small` with `voyage-4-large` at `https://ai.mongodb.com/v1/embeddings` (OpenAI-shaped
  API, key in `MONGODB_API_KEY`, `input_type` `document` / `query`, 1024 dimensions). The baseline stays naive
  (fixed chunks, brute-force cosine, top-k) and labelled so. Look up its price for the cost column.
- One model only, `gpt-6-luna`: cag-mcp on luna ("with MCP"), a grep agent through `codex exec` on luna with
  read-only access to a corpus copy ("without MCP"), and the naive Voyage baseline answering on luna.
- Drop `gpt-6.1-terra`, the Claude Haiku / Sonnet grep agents and the "full corpus, no cache" system. The judge
  (`claude -p` on Opus) stays.

## 4. Research harness under `auth`

- The harness follows `auth`. In `oauth` it runs S1–S4, S6 and S7 and skips S5 (`prewarm`) and S8 (TTL tier and
  long-prompt billing controls) with a note in `REPORT.md`; `--max-usd` does not apply there. `apikey` is unchanged.

## 5. Own plugin marketplace

- Add `.claude-plugin/marketplace.json` named `cag-mcp` with the plugin at `"source": "./"`, so that
  `claude plugin marketplace add kvokka/cag-mcp` and `claude plugin install cag-mcp@cag-mcp` work. Drop the
  "publishing to a plugin marketplace" non-goal from `PRD.md`.

## 6. README image

- Generate a banner on the project's theme (docs → cache → question → `file:line` citations) with Codex image
  generation (a `delegate_task` on `gpt-6.2-sol`), commit it and reference it from the README.

## Unblock condition

Resume when the ChatGPT subscription backend accepts `prompt_cache_options.ttl = "12h"` and a client can send it:
watch [openai/codex#35300](https://github.com/openai/codex/issues/35300),
[openai/codex#29377](https://github.com/openai/codex/issues/29377) and the app-server exposing the per-turn TTL of
[openai/codex#59480](https://github.com/openai/codex/pull/59480) in `turn/start`. To re-test through the
CLIProxyAPI proxy, re-apply the header-scoped `payload.override` rule from kvokka/my-cli-proxy-config#5 (reverted in
#6) and look for a 400 versus `ttl_12h_tokens` in `usage`.
