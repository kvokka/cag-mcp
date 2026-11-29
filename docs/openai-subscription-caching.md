# Why cag-mcp is blocked: prompt caching on the ChatGPT subscription

cag-mcp only pays off when one large cached prefix is reused for hours. The plan was to run on a ChatGPT
subscription through Codex by default, with the 12h prompt cache the public Responses API offers
(`prompt_cache_options.ttl = "12h"`). That cannot be done today. Everything below was checked on 2026-11-28/29 with
Codex CLI 0.172.0 and `gpt-6-luna`, going through a CLIProxyAPI proxy to the ChatGPT Codex backend.

## 1. The subscription backend rejects cache controls

- With `prompt_cache_options.ttl = "12h"` the backend answers
  `400 prompt_cache_options is not supported on this model` on `gpt-6-luna`, `gpt-6.1-terra`, `gpt-6.2-sol` and
  `gpt-6.2-astra`.
- Explicit breakpoints are rejected too: `prompt_cache_breakpoint is not supported on this model`
  ([openai/codex#35300](https://github.com/openai/codex/issues/35300),
  [#51353](https://github.com/openai/codex/issues/51353)).
- CLIProxyAPI strips both fields for that reason
  ([router-for-me/CLIProxyAPI#4915](https://github.com/router-for-me/CLIProxyAPI/issues/4915)), so through the proxy
  a TTL is silently dropped. A proxy `payload.override` rule that re-adds the TTL after the stripping (applied only to
  requests carrying an opt-in header) just surfaced the 400 above; it was reverted.

## 2. Codex cannot send a TTL anyway

- Codex core has a per-turn `prompt_cache_ttl` (`30m` / `12h`) since
  [openai/codex#59480](https://github.com/openai/codex/pull/59480), but the app-server hardcodes it to `None`
  (`codex-rs/app-server/src/request_processors/turn_processor.rs`), `codex exec` has no option for it, and no config
  key (`prompt_cache_ttl`, `model_providers.*`, `model_catalog_json`) sets it.
- Zed's `codex-acp` and `codex mcp-server` wrap the same core and add nothing here.
- openai/codex does not accept external PRs, so this cannot be patched upstream from outside.

## 3. Cache reuse follows the `session-id` header

Cache affinity on the subscription backend comes from the `session-id` HTTP header, not from `prompt_cache_key`
([openai/codex#44716](https://github.com/openai/codex/issues/44716),
[#44862](https://github.com/openai/codex/pull/44862)). Codex sets it to the thread id. Measured with a ~20k-token
prefix and three different questions per strategy:

| Strategy | Prefix reused across questions |
|---|---|
| New thread / `codex exec --ephemeral` / new ACP session per question | no (only Codex's own ~5k-token tool item is cached) |
| Persistent root thread + ephemeral `thread/fork` per question | yes, ~99% (24,704 of 24,913 tokens) |
| One thread, `thread/revert` between questions | yes, ~99%, one question at a time |
| A relay that pins `session-id` per prefix | yes, 28,032 of 28,199 tokens |
| A relay that pins only `prompt_cache_key` | no |

Byte-identical requests still miss now and then.

## 4. The default lifetime is short and undocumented

Responses report `prompt_cache_retention: "24h"` and the `ttl_30m_tokens` / `ttl_12h_tokens` fields, but
`cache_write_tokens` is always 0, so writes cannot be seen at all. Measured with ~10k-token prefixes, each written
once and read for the first time at its horizon (direct Responses requests through the proxy, fixed
`prompt_cache_key`, no TTL fields):

| Hours after the write | Prefixes cached on the first read |
|---|---|
| 0.6 (35 min) | 2 of 2 |
| 1.2 (70 min) | 2 of 2 |
| 3 | 0 of 5 |
| 6 | 0 of 3 |

The default lives somewhere between 70 minutes and 3 hours: far from the 24h the backend reports and from the 12h
this project needs. A read that misses rewrites the entry (the next read 20 s later is cached). The 12-hour point
was dropped: nothing dead at 3 and 6 hours comes back.

## What it means

Through a subscription, every snapshot would be rewritten roughly every hour or two of idle time, with no way to
ask for longer and no way to see the writes. Building on that undocumented default makes no sense. The API-key mode
is not affected (the public API documents the 12h TTL; not yet verified with a key).

We asked OpenAI for cache controls on the subscription route and for the app-server / `codex exec` to expose the TTL
and the cache affinity: [openai/codex#29377](https://github.com/openai/codex/issues/29377#issuecomment-7247337305),
[openai/codex#35300](https://github.com/openai/codex/issues/35300#issuecomment-7247337615). The unblock condition
and the work agreed for that day are in [TODO.md](TODO.md).
