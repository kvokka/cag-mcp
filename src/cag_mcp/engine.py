"""The work behind the tools: choose a snapshot, ask, verify citations, report status."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cag_mcp import citations, provider, store
from cag_mcp.config import PROJECT_FILE, Config, ConfigError, Settings, load_config
from cag_mcp.corpus import Selection, read_file, select
from cag_mcp.overlay import Overlay, compute
from cag_mcp.provider import ProviderError

ClientFactory = Callable[[Settings], Any]


class CorpusError(Exception):
    pass


UserError = (ConfigError, ProviderError, CorpusError)


def default_client_factory(s: Settings) -> Any:
    return provider.make_client(s.provider, s.api_key, s.url)


@dataclass
class Choice:
    snapshot: store.Snapshot | None  # None: the next question builds a new snapshot
    overlay: Overlay
    reason: str


def _tokens(nbytes: int, ratio: float) -> int:
    return round(nbytes / ratio)


def _limit_problems(s: Settings, overlay_tokens: int, snapshot_tokens: int) -> list[str]:
    problems = []
    if s.overlay_max_percent and overlay_tokens > snapshot_tokens * s.overlay_max_percent / 100:
        problems.append(f"over overlay.max_percent ({s.overlay_max_percent}% of the snapshot)")
    if s.overlay_max_tokens and overlay_tokens > s.overlay_max_tokens:
        problems.append(f"over overlay.max_tokens ({s.overlay_max_tokens})")
    return problems


def _overlay_for(snap: store.Snapshot, sel: Selection, s: Settings) -> Overlay:
    """Diff only the files whose hash differs from the manifest."""
    hashes = {p: store.hash_text(t) for p, t in sel.files.items()}
    changed = [p for p, meta in snap.files.items() if hashes.get(p) != meta["sha256"]]
    old = snap.contents([p for p in changed if p in sel.files]) | {p: "" for p in changed if p not in sel.files}
    current = {p: sel.files[p] for p in changed if p in sel.files}
    current |= {p: t for p, t in sel.files.items() if p not in snap.files}
    return compute(old, current, s.overlay_whole_file_percent)


class Engine:
    def __init__(
        self,
        project_root: Path,
        env: dict[str, str] | None = None,
        client_factory: ClientFactory = default_client_factory,
        clock: Callable[[], float] = time.time,
    ):
        self.project_root = project_root
        self.env = env
        self.client_factory = client_factory
        self.clock = clock
        self._clients: dict[tuple, Any] = {}
        self.secrets: set[str] = set()  # every API key seen, scrubbed from error messages by the server

    # --- helpers -----------------------------------------------------------------------------------------------

    def _config(self) -> Config | None:
        cfg = load_config(self.project_root, self.env)
        if cfg:
            self.secrets |= {s.api_key for s in cfg.corpora.values() if s.api_key}
        return cfg

    def hint(self) -> str:
        return (
            f"cag-mcp is not configured for {self.project_root}: there is no {PROJECT_FILE} at the project root. "
            f"Use the `init` skill to create one."
        )

    def _settings(self, cfg: Config, corpus: str) -> Settings:
        if corpus not in cfg.corpora:
            raise CorpusError(f"no corpus `{corpus}` in {PROJECT_FILE}; defined: {', '.join(sorted(cfg.corpora))}")
        return cfg.corpora[corpus]

    def _client(self, s: Settings) -> Any:
        key = (s.provider, s.api_key, s.url)
        if key not in self._clients:
            self._clients[key] = self.client_factory(s)
        return self._clients[key]

    def _select(self, cfg: Config, s: Settings, require: bool = True) -> Selection:
        """The corpus's files, never the server's own state (snapshots, ledgers) of any configured corpus whose
        state_dir is inside the project."""
        exclude = s.exclude
        root = self.project_root.resolve()
        rid = store.repo_id(self.project_root)
        for state in sorted({(c.state_dir / rid).resolve() for c in cfg.corpora.values()}):
            if state.is_relative_to(root):  # glob characters of the directory name match only themselves
                exclude += (re.sub(r"([*?\[])", r"[\1]", state.relative_to(root).as_posix()) + "/**",)
        sel = select(self.project_root, s.include, exclude, s.respect_gitignore)
        if require and not sel.files:
            raise CorpusError(f"corpus `{s.name}` selects no files; check include/exclude in {PROJECT_FILE}")
        return sel

    def _read_cited(self, path: str, sel: Selection) -> str | None:
        """A cited file read again from disk now, after the provider replied; only files of the selection."""
        if path not in sel.files:
            return None
        try:
            return read_file(self.project_root, path)
        except (OSError, UnicodeDecodeError):
            return None

    def _cdir(self, s: Settings) -> Path:
        return store.corpus_dir(s.state_dir, self.project_root, s.name)

    def inventory(self, s: Settings) -> list[tuple[store.Snapshot, store.Ledger]]:
        """The corpus's snapshots with their ledgers, read once."""
        return store.snapshots_with_ledgers(self._cdir(s))

    def choose(
        self, s: Settings, sel: Selection, inventory: list[tuple[store.Snapshot, store.Ledger]] | None = None
    ) -> Choice:
        """Among snapshots predicted alive, the smallest overlay within both limits of its own snapshot; else a new
        snapshot."""
        now = self.clock()
        live, same_files = [], None
        for snap, lg in self.inventory(s) if inventory is None else inventory:
            if snap.model != s.model:
                continue
            ov = _overlay_for(snap, sel, s)
            if lg.pinned and ov.empty:
                return Choice(snap, ov, "built by rebuild for this checkout")
            if lg.alive(now, s.cache_read_extends_ttl):
                live.append((ov, -(lg.last_write or 0), snap.id, snap, lg))
            elif ov.empty:
                same_files = snap
        if not live:
            if same_files:  # the stored prefix is reused instead of rendering the same one again
                return Choice(same_files, Overlay(), "no snapshot with a live cache; same files as a stored snapshot")
            return Choice(None, Overlay(), "no snapshot with a live cache")

        def problems(ov: Overlay, lg: store.Ledger) -> list[str]:
            return _limit_problems(s, _tokens(ov.size, lg.ratio()), lg.prefix_tokens())

        # each candidate is held to its own limits first: a larger snapshot may fit where a smaller one does not
        eligible = [c for c in live if c[0].empty or (s.overlay_enabled and not problems(c[0], c[4]))]
        if not eligible:
            if not s.overlay_enabled:
                return Choice(None, Overlay(), "files changed and the overlay is disabled")
            ov, _, _, _, lg = min(live, key=lambda t: (t[0].size, t[1], t[2]))
            return Choice(None, Overlay(), "smallest overlay is " + " and ".join(problems(ov, lg)))
        ov, _, _, snap, _ = min(eligible, key=lambda t: (t[0].size, t[1], t[2]))
        if ov.empty:
            return Choice(snap, ov, "live cache, no changes")
        return Choice(snap, ov, "live cache with an overlay within limits")

    def _build(self, s: Settings, sel: Selection) -> store.Snapshot:
        est = _tokens(sum(len(t.encode()) for t in sel.files.values()), store.DEFAULT_BYTES_PER_TOKEN)
        if est > s.max_input_tokens:
            raise CorpusError(
                f"corpus `{s.name}` is about {est:,} tokens, over max_input_tokens ({s.max_input_tokens:,}); "
                f"narrow include/exclude or split it into several corpora"
            )
        return store.build(self._cdir(s), sel.files, s.model, s.cache_ttl, self.clock())

    def _cleanup_and_choose(self, s: Settings, sel: Selection) -> Choice:
        """Under the corpus lock from inventory until the chosen snapshot is touched, so cleanup cannot remove a
        candidate while its prefix is read for the overlay, nor the chosen one before the request."""
        cdir = self._cdir(s)
        with store.corpus_lock(cdir):
            store.cleanup(cdir, self.clock())
            choice = self.choose(s, sel)
            if choice.snapshot:
                store.touch(choice.snapshot, self.clock())
        return choice

    def _send(self, s: Settings, snap: store.Snapshot, request: dict[str, Any]) -> Any:
        """Send one request; a cold write is serialized so parallel questions wait for one write."""
        client = self._client(s)

        def call(predicted: bool) -> Any:
            response = provider.create(client, request, s.api_key)
            usage = provider.usage_of(response) if provider.usage_known(response) else None
            snap.record(usage, predicted, s.cache_ttl, provider.request_bytes(request), self.clock())
            return response

        if snap.ledger().alive(self.clock(), s.cache_read_extends_ttl):
            return call(True)
        with store.file_lock(snap.path / "write.lock"):
            if not snap.ledger().alive(self.clock(), s.cache_read_extends_ttl):
                return call(False)
        return call(True)

    # --- tools -------------------------------------------------------------------------------------------------

    def answer(self, question: str, corpus: str = "default") -> dict[str, Any] | None:
        """The answer, `answered`, resolved citations and the request's usage (None when the response carried
        none); None without a project file."""
        cfg = self._config()
        if cfg is None:
            return None
        if not question.strip():
            raise CorpusError("the question is empty")
        s = self._settings(cfg, corpus)
        sel = self._select(cfg, s)
        choice = self._cleanup_and_choose(s, sel)
        snap = choice.snapshot or self._build(s, sel)
        tail = ([choice.overlay.text] if not choice.overlay.empty else []) + [f"Question: {question.strip()}"]
        request = provider.build_request(
            model=s.model,
            prefix=snap.prefix().decode(),
            tail=tail,
            ttl=s.cache_ttl,
            effort=provider.reasoning_effort(s.model, s.reasoning_effort),
            cache_key=f"cag-mcp-{snap.id}",
        )
        if (est := _tokens(provider.request_bytes(request), snap.ledger().ratio())) > s.max_input_tokens:
            raise CorpusError(f"the request is about {est:,} tokens, over max_input_tokens ({s.max_input_tokens:,})")
        response = self._send(s, snap, request)
        usage = provider.usage_of(response) if provider.usage_known(response) else None  # None: billing unknown
        cost = None if usage is None else provider.cost_usd(usage, provider.prices_for(s.model, s.prices), s.cache_ttl)
        try:
            answer = provider.parse_answer(response)
        except ProviderError as e:
            e.usage, e.cost_usd = usage, cost  # the request was answered, so billed, although its answer is unusable
            raise
        return answer | {
            "citations": citations.resolve(answer["citations"], lambda path: self._read_cited(path, sel)),
            "usage": usage,
            "cost_usd": cost,
            "snapshot": snap.id,
            "overlay_bytes": choice.overlay.size,
        }

    def ask(self, question: str, corpus: str = "default") -> str:
        result = self.answer(question, corpus)
        if result is None:
            return self.hint()
        lines = [result["answer"].strip()]
        if not result["answered"]:
            lines.insert(0, "The documentation does not answer this question.")
        if result["citations"]:
            lines += ["", "Citations:"] + [f"- {citations.format_citation(c)}" for c in result["citations"]]
        return "\n".join(lines)

    def rebuild(self, corpus: str = "default") -> str:
        cfg = self._config()
        if cfg is None:
            return self.hint()
        s = self._settings(cfg, corpus)
        sel = self._select(cfg, s)
        with store.corpus_lock(self._cdir(s)):
            store.cleanup(self._cdir(s), self.clock())
        snap = self._build(s, sel)

        def pin(lg: store.Ledger) -> None:
            lg.pinned = True

        lg = snap.update_ledger(pin)
        return (
            f"Snapshot {snap.id} of corpus `{s.name}`: {len(sel.files)} files, about {lg.prefix_tokens():,} tokens. "
            f"Its provider cache is written by the next question."
        )

    def status(self, corpus: str | None = None) -> str:
        cfg = self._config()
        if cfg is None:
            return self.hint()
        names = [corpus] if corpus else sorted(cfg.corpora)
        return "\n\n".join(self._status_one(cfg, self._settings(cfg, n)) for n in names)

    def _status_one(self, cfg: Config, s: Settings) -> str:
        now = self.clock()
        out = [f"## corpus `{s.name}`", f"model: {s.model}, cache_ttl: {s.cache_ttl}"]
        warnings: list[str] = []
        sel = self._select(cfg, s, require=False)
        skipped = ["skipped (not UTF-8): " + ", ".join(sel.skipped)] if sel.skipped else []
        if not sel.files:
            return "\n".join(
                out + [f"error: corpus `{s.name}` selects no files; check include/exclude in {PROJECT_FILE}"] + skipped
            )
        nbytes = sum(len(t.encode()) for t in sel.files.values())
        with store.corpus_lock(self._cdir(s)):  # read-only, but cleanup must not run between inventory and choose
            inventory = self.inventory(s)
            choice = self.choose(s, sel, inventory)
        ledgers = {snap.id: lg for snap, lg in inventory}
        measured = [lg.bytes_per_token for lg in ledgers.values() if lg.bytes_per_token]
        ratio = measured[-1] if measured else store.DEFAULT_BYTES_PER_TOKEN
        est = _tokens(nbytes, ratio)
        out.append(f"files: {len(sel.files)}, about {est:,} tokens ({ratio:.2f} bytes per token)")
        out += skipped
        if est > s.max_input_tokens:
            warnings.append(f"the corpus is over max_input_tokens ({s.max_input_tokens:,}); questions will fail")
        elif est > s.long_prompt_tokens:
            warnings.append(f"the corpus is over long_prompt_tokens ({s.long_prompt_tokens:,})")

        if choice.snapshot is None:
            out.append(f"snapshot in use: none ({choice.reason}); the next question builds one")
        else:
            snap, lg = choice.snapshot, ledgers[choice.snapshot.id]
            exp = lg.expires(s.cache_read_extends_ttl)
            if exp is None:
                cache = "provider cache not written yet; the next question writes it"
            elif exp > now:
                cache = f"cache predicted alive until {_utc(exp)}"
            else:
                cache = f"cache predicted expired since {_utc(exp)}; the next question writes it again"
            out.append(f"snapshot in use: {snap.id}, age {_age(now - lg.created)}, {cache} ({choice.reason})")
            ov_tokens = _tokens(choice.overlay.size, lg.ratio())
            pct = f"{s.overlay_max_percent}% = {lg.prefix_tokens() * s.overlay_max_percent // 100:,} tokens"
            out.append(
                f"overlay: about {ov_tokens:,} tokens ({len(choice.overlay.diffs)} diffs, {len(choice.overlay.whole)} "
                f"whole, {len(choice.overlay.new)} new, {len(choice.overlay.deleted)} deleted); "
                f"limits: max_percent {pct if s.overlay_max_percent else 'off'}, "
                f"max_tokens {f'{s.overlay_max_tokens:,}' if s.overlay_max_tokens else 'off'}"
            )
        last = max(ledgers.items(), key=lambda kv: kv[1].last_request_at or 0, default=None)
        if last and last[1].last_request_at:
            lr = last[1].last_request
            out.append(
                f"last request (snapshot {last[0]}): "
                + (f"cached {lr['cached']:,}, written {lr['written']:,}" if lr else "usage unknown (none reported)")
            )

        totals = {k: sum(lg.tokens.get(k, 0) for lg in ledgers.values()) for k in store.TOKEN_KINDS}
        requests = sum(lg.requests for lg in ledgers.values())
        unknown = sum(lg.requests_without_usage for lg in ledgers.values())
        costs = [
            provider.cost_usd(_usage_sum(part), provider.prices_for(snap.model, s.prices), lg.ttl, long)
            for snap, lg in inventory
            for part, long in (
                ({k: v - lg.tokens_long.get(k, 0) for k, v in lg.tokens.items()}, False),
                (lg.tokens_long, True),
            )
        ]
        cost = "unknown (no prices for the model; tokens only)" if None in costs else f"${sum(costs):.4f}"
        out.append(
            f"cumulative over {len(inventory)} local snapshots, {requests} requests: uncached {totals['uncached']:,}, "
            f"cached {totals['cached']:,}, written {totals['written']:,}, output {totals['output']:,}; "
            f"estimated cost {cost}" + (f" (a known subtotal: {unknown} requests reported no usage)" if unknown else "")
        )
        out.append(
            "cache prediction mismatches: predicted alive but nothing read "
            f"{sum(lg.mismatch_alive_not_read for lg in ledgers.values())}, predicted expired but read "
            f"{sum(lg.mismatch_dead_but_read for lg in ledgers.values())}"
        )
        out += [f"warning: {w}" for w in warnings]
        return "\n".join(out)


def _usage_sum(tokens: dict[str, int]) -> provider.Usage:
    """Cumulative ledger tokens as one Usage, for pricing."""
    t = {k: tokens.get(k, 0) for k in store.TOKEN_KINDS}
    return provider.Usage(
        input=t["uncached"] + t["cached"] + t["written"],
        cached=t["cached"],
        written=t["written"],
        written_30m=t["written_30m"],
        written_12h=t["written_12h"],
        output=t["output"],
    )


def _age(seconds: float) -> str:
    minutes = int(seconds // 60)
    return (
        f"{minutes // 1440}d {minutes // 60 % 24}h {minutes % 60}m"
        if minutes >= 1440
        else f"{minutes // 60}h {minutes % 60}m"
    )


def _utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d %H:%M UTC")
