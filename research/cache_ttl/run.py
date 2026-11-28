"""Cache research harness: how long does the provider prompt cache really live? (PRD section 11)

    uv run research/cache_ttl/run.py --smoke             # one small write and read, checks the provider facts
    uv run research/cache_ttl/run.py                     # the ~26-hour schedule; restart the same command to resume
    uv run research/cache_ttl/run.py --dry-run           # the whole schedule against the fake client, in seconds

Every time point gets its own prefix, made unique by a salt at its very start, because a read may itself change
the lifetime. Every request sets its cache boundaries with explicit breakpoints. The schedule is persisted in the
run directory; on restart the finished steps and the spend are taken from records.jsonl, so a step whose records
(all its parallel copies) were written is never sent again. A `pending` line goes to the journal before a step's
requests; copies whose records a crash lost count at the guard's worst-case estimate, and a last line cut off by a
crash is moved to records.torn before anything is appended. Each record carries its planned and actual UTC time
and the hours since the actual write of the entry it reads. REPORT.md is regenerated from the records.
`--max-usd` stops before the worst-case estimate of the next request (input, tail, output cap, parallel copies,
price tier) would exceed it, in --smoke too; a model without known prices is refused. Each request is one transport
attempt (no SDK retries); a failure that may have reached the provider, such as a timeout, and a response without
usage are charged at their estimate.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cag_mcp import provider, reporting
from cag_mcp.fake import FakeClient

H = 3600.0
HERE = Path(__file__).resolve().parent
SHORT, LONG_EXTRA = 5_000, 50_000
TAIL = "Reply with the single word OK."
OVERLAY = "Overlay: one more paragraph that follows the cached prefix.\n" * 20
MAX_OUTPUT_TOKENS = 16  # every research request is capped here; the --max-usd estimate counts all of it
# The guard estimates tokens from bytes with fewer bytes per token than English prose has, to stay on the safe side.
GUARD_BYTES_PER_TOKEN = 3.0
EARLY_READ_H, EXTENSION_ENDS = 11, (13, 23)  # the extension trials: a read at 11 h, then one terminal read
# A trial and its control are compared only when their terminal reads ran at actual ages this close.
COMPARABLE_H = 0.25
CANARY_TS = (1, 6, 12.5, 18)  # the planned hours of the S3 and S4 A pairs
# An A pair is counted only when its short and long reads ran (dispatch to return) at most this many seconds apart.
PAIR_SECONDS = 300
PREWARM_DELAYS = (1, 11, 12.5, 14)  # the planned hours of the S5 prewarm reads; S1 at 55k reads at each of them
SCENARIOS = {
    "S1": "Lifetime without reads: write, one read after a delay; prefix sizes 5k, 55k and 220k tokens",
    "S2": "Does a read extend a 12h entry: write, read at 11 h, then at 13 h and 23 h (one trial per end point, each "
    "with a control that skips the 11 h read)",
    "S3": "Canary: a 5k prefix and the same 5k plus 50k, written separately (the long write carries breakpoints at "
    "5k and 55k). A: at T ask the short prefix, then at once the long one, each with one breakpoint at its own end; "
    "do they agree? B: does a short read at 11 h extend the long entry (a long read at 13 h or 23 h, one trial per end "
    "point, each with a control that skips the short read)?",
    "S4": "As S3, but the long prefix is written in one piece (one breakpoint at 55k) and the short one is never "
    "written on its own. A: short and long reads at T; B: a short read at 11 h, then a long read at 13 h or 23 h, "
    "with controls as in S3",
    "S5": "prewarm: does it live as long as a normal write; what it costs and does on a live entry",
    "S6": "Tail: prefix plus overlay - is the prefix billed again as a write; is the tail cached",
    "S7": "Parallel cold start: 5 requests at once - how many writes are billed",
    "S8": "Controls: the 30m tier, and the bill above 272k input tokens",
}


# --- the plan ----------------------------------------------------------------------------------------------------


def plan() -> list[dict[str, Any]]:
    """Steps: {id, scenario, probe, at (seconds from start), action, prefix: [segment...], breaks, ttl, n}.

    A prefix is a list of segments; a segment is (salt, tokens). `breaks` are the segment counts after which the
    request puts an explicit cache breakpoint, by default only at the end. That is how S3 and S4 control which
    boundary each request writes and reads.
    """
    steps: list[dict[str, Any]] = []

    def add(
        scenario: str,
        probe: str,
        at_h: float,
        action: str,
        prefix: list,
        ttl: str = "12h",
        n: int = 1,
        breaks: list[int] | None = None,
    ):
        steps.append(
            {
                "id": f"{probe}@{at_h:g}h:{action}:{len([s for s in steps if s['probe'] == probe])}",
                "scenario": scenario,
                "probe": probe,
                "at": at_h * H,
                "action": action,
                "prefix": prefix,
                "breaks": breaks or [len(prefix)],
                "ttl": ttl,
                "n": n,
            }
        )

    for size in (5_000, 55_000, 220_000):
        for delay in (0.5, 1, 3, 6, 11, 12.5, 14, 18, 24):
            p = f"S1-{size // 1000}k-{delay:g}h"
            add("S1", p, 0, "write", [[p, size]])
            add("S1", p, delay, "read", [[p, size]])

    # Extension (S2, and the B arms of S3 and S4): per end point a trial (write, the early read at 11 h, one terminal
    # read) and a control (the same writes, the terminal read alone), each on its own salted prefix.
    for end in EXTENSION_ENDS:
        for p, early in ((f"S2-{end}h", True), (f"S2-ctl-{end}h", False)):
            add("S2", p, 0, "write", [[p, 55_000]])
            if early:
                add("S2", p, EARLY_READ_H, "read", [[p, 55_000]])
            add("S2", p, end, "read", [[p, 55_000]])

    for sid, separate in (("S3", True), ("S4", False)):

        def write_pair(p: str, sid: str = sid, separate: bool = separate) -> tuple[list, list]:
            short, long = [[p, SHORT]], [[p, SHORT], [p + "+", LONG_EXTRA]]
            if separate:  # S3: the short prefix on its own, then the long one with breakpoints at both ends
                add(sid, p, 0, "write", short)
                add(sid, p, 0, "write", long, breaks=[1, 2])
            else:  # S4: the long prefix in one piece, the short one never written on its own
                add(sid, p, 0, "write", long)
            return short, long

        for t in CANARY_TS:
            p = f"{sid}A-{t:g}h"
            short, long = write_pair(p)
            add(sid, p, t, "read", short)
            add(sid, p, t, "read", long)
        for end in EXTENSION_ENDS:
            for p, early in ((f"{sid}B-{end}h", True), (f"{sid}B-ctl-{end}h", False)):
                short, long = write_pair(p)
                if early:
                    add(sid, p, EARLY_READ_H, "read", short)
                add(sid, p, end, "read", long)

    for delay in PREWARM_DELAYS:
        p = f"S5-prewarm-{delay:g}h"
        add("S5", p, 0, "prewarm", [[p, 55_000]])
        add("S5", p, delay, "read", [[p, 55_000]])
    p = "S5-live"
    add("S5", p, 0, "write", [[p, 55_000]])
    add("S5", p, 1, "prewarm", [[p, 55_000]])
    add("S5", p, 12.5, "read", [[p, 55_000]])

    p = "S6"
    add("S6", p, 0, "write", [[p, 55_000]])
    add("S6", p, 0.5, "tail", [[p, 55_000]])
    add("S6", p, 1, "tail", [[p, 55_000]])

    add("S7", "S7", 0, "parallel", [["S7", 55_000]], n=5)
    add("S7", "S7", 0.25, "read", [["S7", 55_000]])

    for delay in (0.33, 0.67, 2):
        p = f"S8-30m-{delay:g}h"
        add("S8", p, 0, "write", [[p, 5_000]], ttl="30m")
        add("S8", p, delay, "read", [[p, 5_000]], ttl="30m")
    p = "S8-long"
    add("S8", p, 0, "write", [[p, 300_000]])
    add("S8", p, 0.5, "read", [[p, 300_000]])
    return sorted(steps, key=lambda s: (s["at"], s["id"]))


def segment_text(run_id: str, salt: str, tokens: int) -> str:
    """About `tokens` tokens of stable filler, with the salt at the very start."""
    head = f"[cache research run {run_id}, salt {salt}]\n"
    line = "Sentence {i:07d} of the cache research filler, identical on every request of this probe.\n"
    n = max(1, (tokens * 4 - len(head)) // len(line.format(i=0)))
    return head + "".join(line.format(i=i) for i in range(n))


def prefix_text(run_id: str, segments: list) -> str:
    return "".join(segment_text(run_id, salt, tok) for salt, tok in segments)


# --- running -----------------------------------------------------------------------------------------------------


def prefix_key(step: dict[str, Any]) -> str:
    return "+".join(salt for salt, _ in step["prefix"])


def load_journal(run_dir: Path) -> list[dict[str, Any]]:
    """Every complete line of records.jsonl: `pending` entries (written before a step's requests go out) and
    records. A line cut off by a crash is left out."""
    path = run_dir / "records.jsonl"
    out = []
    for line in path.read_text().splitlines() if path.is_file() else []:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            out.append(entry)
    return out


def repair_journal(run_dir: Path) -> None:
    """Cut a last line that a crash left without its newline, so the next append starts on a line of its own."""
    path = run_dir / "records.jsonl"
    if not path.is_file():
        return
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    keep = data[: data.rfind(b"\n") + 1]
    with (run_dir / "records.torn").open("ab") as torn:  # kept for inspection only
        torn.write(data[len(keep) :] + b"\n")
    with path.open("r+b") as f:
        f.truncate(len(keep))


@dataclass
class Journal:
    """The journal reconciled: finished steps, their records, and the spend including requests whose records were
    lost (counted at the guard's worst-case estimate per missing copy)."""

    done: set[str]
    records: list[dict[str, Any]]  # the records of each finished step's complete attempt
    spent: float


def reconcile(entries: list[dict[str, Any]]) -> Journal:
    attempts: dict[str, dict[str, Any]] = {}
    for e in entries:
        a = attempts.setdefault(e.get("attempt") or e["step"], {"pending": None, "records": {}})
        if e.get("pending"):
            a["pending"] = e
        else:
            a["records"][e.get("replica", 0)] = e
    done, records, spent = set(), [], 0.0
    for a in attempts.values():
        recs = list(a["records"].values())
        spent += sum(r.get("cost_usd") or 0.0 for r in recs)
        n = (a["pending"] or {}).get("n") or (recs[0].get("replicas", 1) if recs else 1)
        if a["pending"] and len(recs) < n:  # sent, but not every copy's record reached the disk
            spent += (n - len(recs)) * a["pending"]["estimate_usd"] / n
        if recs and len(recs) == n and recs[0]["step"] not in done:
            done.add(recs[0]["step"])
            records += sorted(recs, key=lambda r: r.get("replica", 0))
    return Journal(done, records, spent)


def load_records(run_dir: Path) -> list[dict[str, Any]]:
    """The records of every finished step."""
    return reconcile(load_journal(run_dir)).records


class GuardStop(Exception):
    pass


@dataclass
class Runner:
    run_dir: Path
    client: Any
    model: str
    max_usd: float
    clock: Callable[[], float]
    sleep: Callable[[float], None]
    api_key: str | None = None
    dry_run: bool = False

    def __post_init__(self) -> None:
        if not (math.isfinite(self.max_usd) and self.max_usd >= 0):
            raise ValueError(f"--max-usd must be a finite amount of 0 or more, not {self.max_usd}")
        prices = provider.prices_for(self.model)
        if prices is None:
            raise ValueError(f"no known prices for model `{self.model}`: the --max-usd guard cannot estimate spend")
        self.prices = prices
        self.spent = 0.0
        self._lock = threading.Lock()  # the parallel copies of S7 add to `spent` at once
        self.keeps_cache = False  # only a dry run's schedule persists the fake's cache; a smoke check never does
        self.sizes: dict[tuple, int] = {}  # (prefix key, breakpoints) -> the provider's count up to the last breakpoint

    @property
    def state_path(self) -> Path:
        return self.run_dir / "schedule.json"

    def load_or_create(self, scenarios: set[str]) -> dict[str, Any]:
        """The saved schedule, reconciled with the records: a step with a record is done and its cost is spent."""
        self.keeps_cache = self.dry_run
        if self.state_path.is_file():
            state = json.loads(self.state_path.read_text())
            mode = {True: "a dry run", False: "a live run"}
            if state["model"] != self.model:
                raise ValueError(f"{self.run_dir} is a run of `{state['model']}`, not `{self.model}`")
            if bool(state.get("dry_run")) != self.dry_run:
                raise ValueError(f"{self.run_dir} is {mode[bool(state.get('dry_run'))]}; resume it the same way")
            repair_journal(self.run_dir)
            journal = reconcile(load_journal(self.run_dir))
            state["done"] = [s["id"] for s in state["steps"] if s["id"] in journal.done]
            state["spent_usd"] = self.spent = journal.spent
            if self.dry_run and self.fake_cache_path.is_file():  # the simulated cache lives on with the schedule
                self.client.load(json.loads(self.fake_cache_path.read_text()))
            self.save(state)
            return state
        state = {
            "run_id": uuid.uuid4().hex[:12],
            "model": self.model,
            "dry_run": self.dry_run,
            "start": self.clock(),
            "steps": [s for s in plan() if s["scenario"] in scenarios],
            "done": [],
            "spent_usd": 0.0,
            "stopped": None,
        }
        self.save(state)
        return state

    @property
    def fake_cache_path(self) -> Path:
        return self.run_dir / "fake_cache.json"

    def keep_fake_cache(self) -> None:
        """A dry run keeps the fake's cache beside the journal after every request, so a resumed process reads the
        entries the last one wrote (and those of a request it lost) instead of an empty cache."""
        if not (self.keeps_cache and hasattr(self.client, "dump")):
            return
        with self._lock:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.fake_cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.client.dump()))
            os.replace(tmp, self.fake_cache_path)

    def save(self, state: dict[str, Any]) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        os.replace(tmp, self.state_path)

    def checkpoint(self, state: dict[str, Any], step: dict[str, Any]) -> None:
        state["done"].append(step["id"])
        state["spent_usd"] = self.spent
        self.save(state)

    def estimate(self, req: dict[str, Any], n: int = 1) -> float:
        """Worst case of `n` copies of the request: every input token written at its TTL, the whole output cap
        used, and the long-prompt tier when the estimated input is above its threshold."""
        tokens = math.ceil(provider.request_bytes(req) / GUARD_BYTES_PER_TOKEN)
        ttl = req["prompt_cache_options"].get("ttl", "30m")
        usage = provider.Usage(
            input=tokens, written=tokens, output=req["max_output_tokens"], **{f"written_{ttl}": tokens}
        )
        return n * provider.cost_usd(usage, self.prices, ttl)

    def guard(self, req: dict[str, Any], n: int, label: str) -> float:
        """The worst-case estimate of the next request; GuardStop when it would take the spend over the limit."""
        est = self.estimate(req, n)
        if self.spent + est > self.max_usd:
            raise GuardStop(
                f"--max-usd guard: spent ${self.spent:.6f}, next {label} could cost ${est:.6f}, "
                f"limit ${self.max_usd:.6f}"
            )
        return est

    def request(self, run_id: str, step: dict[str, Any]) -> dict[str, Any]:
        segments, breaks = step["prefix"], step.get("breaks") or [len(step["prefix"])]
        parts = [prefix_text(run_id, segments[a:b]) for a, b in zip([0] + breaks, breaks, strict=False)]
        req = provider.build_request(
            model=self.model,
            prefix=parts,
            tail=[OVERLAY, TAIL] if step["action"] == "tail" else [TAIL],
            ttl=step["ttl"],
            effort=provider.reasoning_effort(self.model, None),
            cache_key=f"cag-research-{run_id}-{step['probe']}",
            prewarm=step["action"] == "prewarm",
            structured=False,
        )
        req["max_output_tokens"] = MAX_OUTPUT_TOKENS
        return req

    def call(self, req: dict[str, Any], estimate: float, timed: bool = False) -> dict[str, Any]:
        """One request (one transport attempt: the live client has no automatic retries). A failure that may have
        reached the provider, such as a timeout, and a response without usage are charged at `estimate`, the guard's
        worst case for this copy, and recorded as errors (no cache observation); only a 4xx refusal is unbilled.
        `timed` adds `sent_ts` and `done_ts`, the run clock right before and after the client call."""
        started = time.monotonic()

        def unknown(error: str, billed: bool = True) -> dict[str, Any]:
            out: dict[str, Any] = {"error": error, "seconds": round(time.monotonic() - started, 3)} | span
            if billed:
                with self._lock:
                    self.spent += estimate
                out |= {"cost_usd": estimate, "cost_estimated": True}
            return out

        sent, failure = self.clock(), None
        try:
            response = provider.create(self.client, req, self.api_key)
        except provider.ProviderError as e:
            failure = e
        finally:
            done = self.clock()
            self.keep_fake_cache()
        span = {"sent_ts": sent, "done_ts": done} if timed else {}
        if failure is not None:
            return unknown(str(failure), not failure.unbilled)
        if getattr(response, "usage", None) is None:  # no billing data: neither its cost nor its cache effect is known
            return unknown("the response carries no usage: its cost and cache effect are unknown")
        u = provider.usage_of(response)
        cost = provider.cost_usd(u, self.prices, req["prompt_cache_options"].get("ttl", "30m"))
        with self._lock:
            self.spent += cost
        return {
            "usage": {k: getattr(u, k) for k in ("input", "cached", "written", "written_30m", "written_12h", "output")},
            "uncached": u.uncached,
            "tier": "long" if provider.is_long(u.input) else "standard",
            "cost_usd": cost,
            "output_text": (getattr(response, "output_text", "") or "")[:40],
            "seconds": round(time.monotonic() - started, 3),
        } | span

    def run(self, scenarios: set[str]) -> int:
        state = self.load_or_create(scenarios)
        state["stopped"] = None
        records = load_records(self.run_dir)
        journal = self.run_dir / "records.jsonl"
        sent_before = {e["step"] for e in load_journal(self.run_dir) if e.get("pending")}
        for step in state["steps"]:
            if step["id"] in state["done"]:
                continue
            planned = state["start"] + step["at"]
            if planned > self.clock():
                self.sleep(planned - self.clock())
            req = self.request(state["run_id"], step)
            size_key = (prefix_key(step), tuple(step.get("breaks") or ()))
            if size_key not in self.sizes and (n := provider.prefix_tokens(self.client, req, self.api_key)) is not None:
                self.sizes[size_key] = n
            try:
                estimate = self.guard(req, step["n"], f"step {step['id']}")
            except GuardStop as e:
                state["stopped"] = str(e)
                self.save(state)
                print(state["stopped"], file=sys.stderr)
                write_report(self.run_dir, state)
                return 2
            attempt = uuid.uuid4().hex[:12]
            pending = {
                "pending": True,
                "step": step["id"],
                "attempt": attempt,
                "n": step["n"],
                "estimate_usd": estimate,
            }
            with journal.open("a") as f:  # before the requests: a crash after them still counts their spend
                f.write(json.dumps(pending) + "\n")
            actual = self.clock()
            if step["action"] == "parallel":
                results: list[dict[str, Any]] = [{}] * step["n"]

                def one(i: int, results: list = results, req: dict = req, each: float = estimate / step["n"]) -> None:
                    results[i] = self.call(req, each, timed=True)  # each copy's own span around its client call

                threads = [threading.Thread(target=one, args=(i,)) for i in range(step["n"])]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
            else:
                results = [self.call(req, estimate, timed=True)]
            new = []
            for i, result in enumerate(results):
                ts = result.get("sent_ts", actual)  # each request's (each parallel copy's) own dispatch time
                write = _write_span(records, step, (ts, result.get("done_ts", ts)), result)
                new.append(
                    {
                        "step": step["id"],
                        "scenario": step["scenario"],
                        "probe": step["probe"],
                        "prefix_key": prefix_key(step),
                        "action": step["action"],
                        "ttl": step["ttl"],
                        "prefix_tokens": sum(tok for _, tok in step["prefix"]),
                        "breakpoints": step.get("breaks") or [len(step["prefix"])],
                        # the independent bound on the tokens up to the last breakpoint (`provider.prefix_tokens`)
                        "breakpoint_tokens": self.sizes.get(size_key),
                        "planned_utc": _iso(planned),
                        "actual_utc": _iso(ts),
                        "actual_ts": ts,
                        "hours_after_start": round((ts - state["start"]) / H, 4),
                        # dispatch to dispatch, rounded for display only: the report compares ages from the call
                        # boundaries of the write (write_ts, write_done_ts) and of this request (actual_ts, done_ts)
                        "hours_after_write": None if write is None else round((ts - write[0]) / H, 4),
                        "write_ts": None if write is None else write[0],
                        "write_done_ts": None if write is None else write[1],
                        "attempt": attempt,
                        "replica": i,
                        "replicas": step["n"],
                        # an interrupted earlier attempt may have written this entry already: not a cold start
                        "retry": step["id"] in sent_before,
                    }
                    | result
                )
            with journal.open("a") as f:
                f.write("".join(json.dumps(r) + "\n" for r in new))
            records += new
            self.checkpoint(state, step)
        write_report(self.run_dir, state)
        return 0


def _write_span(
    records: list[dict[str, Any]],
    step: dict[str, Any],
    span: tuple[float, float],
    result: dict[str, Any] | None = None,
) -> tuple[float, float] | None:
    """The call boundaries (dispatch, return) of the request that wrote the entry this step reads: this step's own
    `span` for a step that writes (unless its usage shows that it only read an entry and wrote nothing, like a
    prewarm of a live entry), else those of the latest earlier request of the probe that billed a write of the same
    prefix (a read that missed writes the entry again) that reached as far as any of them (a write of fewer tokens
    left the entry at the breakpoint as it was), else of any prefix of the probe (S4 never writes the short prefix on
    its own), else None: no write was observed (it failed, or its response carried no usage), so the age of what this
    step reads is unknown. The write happened somewhere within those boundaries."""
    writes = [r for r in records if r["probe"] == step["probe"] and r.get("usage", {}).get("written")]
    same = [r for r in writes if r["prefix_key"] == prefix_key(step)]
    reach = max((r["usage"]["cached"] + r["usage"]["written"] for r in same), default=0)
    same = [r for r in same if r["usage"]["cached"] + r["usage"]["written"] >= reach]
    usage = (result or {}).get("usage")
    if step["action"] == "parallel" or (
        step["action"] in ("write", "prewarm") and not (usage and usage["cached"] and not usage["written"])
    ):
        return span
    if not writes:
        return None
    w = max(same or writes, key=lambda r: r["actual_ts"])
    return w["actual_ts"], _done(w)


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _iso_ms(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%H:%M:%S.%f")[:-3]


# --- the report --------------------------------------------------------------------------------------------------


def _hit(r: dict[str, Any]) -> str:
    if "error" in r:
        return "error"
    u = r["usage"]
    return ("read" if u["cached"] else "no read") + (", write" if u["written"] else "")


def _done(r: dict[str, Any]) -> float:
    """When the request `r` returned (a record without call boundaries: when it went out)."""
    return r.get("done_ts", r["actual_ts"])


def _between(a: dict[str, Any], b: dict[str, Any]) -> tuple[float, float]:
    """Hours from what request `a` did to what request `b` did, unrounded: the least and the most that their call
    boundaries allow (from `a`'s return to `b`'s dispatch, from `a`'s dispatch to `b`'s return)."""
    return (b["actual_ts"] - _done(a)) / H, (_done(b) - a["actual_ts"]) / H


def _written(r: dict[str, Any]) -> dict[str, Any] | None:
    """The call boundaries of the observed write of the entry `r` reads, shaped as a record; None without one."""
    if "write_ts" not in r:  # a hand-built row without timestamps: its age only
        a = r["hours_after_write"]
        return None if a is None else {"actual_ts": r["actual_ts"] - a * H}
    if r["write_ts"] is None:
        return None
    return {"actual_ts": r["write_ts"], "done_ts": r.get("write_done_ts") or r["write_ts"]}


def _ages(r: dict[str, Any]) -> tuple[float, float] | None:
    """The youngest and the oldest age, in hours, that the entry `r` reads can have had while `r` ran, from the call
    boundaries of its observed write and of `r`; None when no write was observed. Every inference from an age must
    hold across this whole range."""
    w = _written(r)
    return None if w is None else _between(w, r)


def _range_h(lo: float, hi: float) -> str:
    """A range of hours for display; one value when it is the same at two decimals."""
    a, b = round(lo, 2), round(hi, 2)
    return f"{a:g}" if a == b else f"{a:g} to {b:g}"


def _before(r: dict[str, Any], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The successful requests of `r`'s probe that come before `r` in `rows`."""
    i = next((i for i, x in enumerate(rows) if x is r), len(rows))
    return [x for x in rows[:i] if x["probe"] == r["probe"] and "error" not in x]


def _count(r: dict[str, Any], rows: list[dict[str, Any]] = ()) -> int | None:
    """The provider's count of `r`'s request cut after its last breakpoint (`breakpoint_tokens`, from
    `provider.prefix_tokens`); when its own count is missing (the count endpoint failed, say on a resumed run), the
    largest count recorded in `rows` for the same rendered prefix (its probe and prefix): the same text counts alike."""
    if r.get("breakpoint_tokens") is not None:
        return r["breakpoint_tokens"]
    same = [
        x["breakpoint_tokens"]
        for x in rows
        if x.get("probe") == r["probe"]
        and x["prefix_key"] == r["prefix_key"]
        and x.get("breakpoint_tokens") is not None
    ]
    return max(same, default=None)


def _reached(r: dict[str, Any], rows: list[dict[str, Any]] = ()) -> bool:
    """Whether the successful request `r` read or wrote everything up to its last breakpoint: its cached plus written
    tokens are exactly the provider's count of the request cut after it (`_count`, `provider.whole_prefix`). Uncached
    input alone cannot show this: the same usage comes from a whole prefix and a tail or from a shorter cached span and
    more uncached input. Without a count, or with usage above it (`_contradicts`), nothing is shown."""
    u = r.get("usage") or {}
    if "error" in r or "input" not in u:
        return False
    return provider.whole_prefix(u["cached"], u["written"], _count(r, rows)) is True


def _contradicts(r: dict[str, Any], rows: list[dict[str, Any]] = ()) -> bool:
    """Whether `r` read or wrote more tokens in all (cached plus written, a miss's write included) than the provider
    counts up to its breakpoint (`_count`), which is at least the size of that prefix: its usage and the count
    contradict each other, so neither gives the size, and its usage shows no state of its entry."""
    u, count = r.get("usage") or {}, _count(r, rows)
    return "error" not in r and "input" in u and count is not None and u["cached"] + u["written"] > count


def _coverage(r: dict[str, Any], rows: list[dict[str, Any]]) -> tuple[int | None, str]:
    """The tokens up to `r`'s breakpoint that a whole-entry read takes, and where that number comes from; None (with
    the bounds that were observed) when no observed request of its probe and prefix up to `r` (`r` included) covered
    exactly the provider's count of the prefix (`_reached`), the only independent evidence of the breakpoint's size,
    or when any of them covered more than its count (`_contradicts`): the evidence then contradicts itself.

    Otherwise the size lies between the most that any of them covered (cached plus written: a lower bound, which a
    later request that covers fewer tokens does not shrink) and that count (an upper bound), and is undecided.
    """
    same = [x for x in _before(r, rows) if x["prefix_key"] == r["prefix_key"]] + [r]
    if bad := [x for x in same if _contradicts(x, rows)]:
        x = bad[0]
        return None, (
            f"a request of its prefix read or wrote {x['usage']['cached'] + x['usage']['written']:,} tokens, more "
            f"than the {_count(x, rows):,} the provider counts up to its breakpoint: the usage contradicts the "
            "count, so the size of its breakpoint is undecided"
        )
    if proof := [x for x in same if _reached(x, rows)]:  # the largest count, should blocks split the prefix differently
        return max(_count(x, rows) for x in proof + [r] if _count(x, rows) is not None), "counted up to its breakpoint"
    reach = max((x["usage"]["cached"] + x["usage"]["written"] for x in same if "usage" in x), default=0)
    count = _count(r, rows)
    bound = f"at most {count:,} by the provider's count up to its breakpoint" if count is not None else "never counted"
    return None, (
        f"no observed request of its prefix reached the size of its breakpoint, which is at least {reach:,} (the most "
        f"any of them read or wrote) and {bound}"
    )


def _state(r: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    """What the successful read `r` shows about its own entry: `full`, `none` or `partial`.

    `full`: it read exactly its prefix's coverage (`_coverage`). `none`: its entry was not read: no cached tokens,
    or exactly what an earlier observed request of a shorter prefix of the probe left (the 5k start of an S3 long
    read). `partial`: anything else, also a read whose coverage nothing establishes, or whose cached plus written
    tokens exceed the count of its prefix (`_contradicts`, checked first: a miss that wrote more than the count is no
    miss either): it shows neither a live nor a gone entry. Any cached tokens, or most of the input, do not show that
    the whole entry was read.
    """
    u = r["usage"]
    if _contradicts(r, rows):
        return "partial"
    if not u["cached"]:
        return "none"
    cover, _ = _coverage(r, rows)
    if cover is not None and u["cached"] == cover:
        return "full"
    starts = {
        x["usage"]["cached"] + x["usage"]["written"]
        for x in _before(r, rows)
        if r["prefix_key"].startswith(x["prefix_key"] + "+")
    }
    return "none" if u["cached"] in starts else "partial"


def _cover(r: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    """The raw usage behind `_state`, for a line of the report."""
    u = r["usage"]
    cover, source = _coverage(r, rows)
    if cover is None:
        return (
            f"cached {u['cached']:,}, written {u['written']:,}; {source}, so whether it read the whole entry is unknown"
        )
    return f"cached {u['cached']:,} of the {cover:,} tokens {source}, written {u['written']:,}"


def _mark_lost(records: list[dict[str, Any]]) -> None:
    """Set `after_lost` on every read whose probe had, at or before it, a request replayed after an interrupted
    attempt or one that failed after it may have reached the provider: the entry it read may come from a lost write,
    so its age counts only from the last observed write."""
    lost = [(r["probe"], r["actual_ts"]) for r in records if r.get("retry") or r.get("cost_estimated")]
    for r in records:
        r["after_lost"] = r["action"] not in ("write", "prewarm", "parallel") and any(
            p == r["probe"] and ts <= r["actual_ts"] for p, ts in lost
        )


def _age_text(r: dict[str, Any]) -> str | None:
    """The rounded age for display: one value, or the range the call boundaries allow when it is wider."""
    ages = _ages(r)
    if ages is None:
        return None
    if round(ages[0], 4) == round(ages[1], 4) or r.get("write_ts") == r["actual_ts"]:  # exact, or its own write
        return f"{r['hours_after_write']:g}"
    return _range_h(*ages)


def _h(r: dict[str, Any]) -> str:
    """The rounded age for display."""
    age = _age_text(r)
    if age is None:
        return "an unknown age (no write observed)"
    if r.get("after_lost") or (r.get("retry") and r["action"] not in ("write", "prewarm", "parallel")):
        return f"{age} h from the last observed write (a lost attempt may have written later)"
    return f"{age} h"


def _hours(rows: list[dict[str, Any]]) -> str:
    return ", ".join(_h(r) for r in rows) or "none"


def _ttl_hours(ttl: str) -> float:
    return provider.TTL_SECONDS[ttl] / H


def _rows(records: list[dict[str, Any]], **match: Any) -> list[dict[str, Any]]:
    return [r for r in records if "error" not in r and all(r.get(k) == v for k, v in match.items())]


def _lifetime(reads: list[dict[str, Any]], ttl: str, label: str, rows: list[dict[str, Any]]) -> list[str]:
    """Lifetime claims from `reads` whose original write was observed, billed in the `ttl` tier and reached its
    breakpoint (`_wrote`; a partial write leaves an entry of another size than the label, a write in another tier one
    of another lifetime) and whose probe (in `rows`) was never sent again
    after an interrupted attempt: a lost request may have written or read the entry."""
    replayed = {r["probe"] for r in rows if r.get("retry")}
    excluded = [r for r in reads if _ages(r) is None or r["probe"] in replayed or not _wrote(rows, r, ttl)]
    reads = [r for r in reads if r not in excluded]
    partial = [r for r in reads if _state(r, rows) == "partial"]
    hit = [r for r in reads if _state(r, rows) == "full"]
    miss = [r for r in reads if _state(r, rows) == "none"]
    out = [f"{label}: reads that hit at {_hours(hit)} after the write; reads that missed at {_hours(miss)}."]
    if excluded:
        out.append(
            f"{label}: {len(excluded)} reads ({', '.join(r['probe'] for r in excluded)}) are left out of the lifetime: "
            f"their original write was not observed, did not reach its breakpoint or was not billed in the {ttl} "
            "tier, or their probe was sent again after an interrupted attempt."
        )
    if partial:
        out.append(
            f"{label}: reads not shown to have taken their whole entry are left out of the lifetime: "
            + "; ".join(f"{r['probe']} at {_h(r)} ({_cover(r, rows)})" for r in partial)
            + "."
        )
    ttl_h = _ttl_hours(ttl)
    early = [r for r in miss if _ages(r)[1] < ttl_h]
    unclear = [r for r in miss if _ages(r)[0] < ttl_h <= _ages(r)[1]]
    within = [r for r in hit if _ages(r)[1] < ttl_h]
    late = [r for r in hit if _ages(r)[0] >= ttl_h]
    if early:
        out.append(
            f"A read missed before the documented {ttl} minimum ({_hours(early)}): entries can die early, so "
            "warm-up is worth studying for this size."
        )
    elif unclear:
        out.append(
            f"A read missed at an age that may lie within the documented {ttl} minimum ({_hours(unclear)}, from the "
            "call boundaries of the write and the read): cannot tell whether entries die early."
        )
    elif within:  # only reads that ran inside the minimum say anything about it
        oldest = max(within, key=lambda r: _ages(r)[1])
        out.append(
            f"No read missed before the documented {ttl} minimum (reads within it hit up to {_h(oldest)}): "
            "within that span the server needs no warm-up."
        )
    elif reads:
        out.append(f"No counted read ran within the documented {ttl} minimum: this says nothing about early deaths.")
    if late:
        out.append(f"Reads hit past {ttl} ({_hours(late)}): the backend kept the entry longer than the minimum.")
    if straddle := [r for r in hit if _ages(r)[0] < ttl_h <= _ages(r)[1]]:
        out.append(
            f"Reads that hit at an age that may lie on either side of the {ttl} minimum ({_hours(straddle)}) count "
            "neither as within it nor past it."
        )
    return out


def _planned_h(r: dict[str, Any]) -> float:
    """The planned hour of a record's step, from its id `probe@<hours>h:action:n`."""
    return float(r["step"].split("@", 1)[1].split("h:", 1)[0])


def _billed_in(r: dict[str, Any], ttl: str) -> bool:
    """Whether `r` billed a write and the usage's per-TTL split puts all of it in the `ttl` tier: a write billed in
    another tier, or with no split, leaves an entry whose lifetime the `ttl` comparison does not describe."""
    u = r.get("usage") or {}
    return bool(u.get("written")) and u.get(f"written_{ttl}") == u["written"]


def _wrote(rows: list[dict[str, Any]], read: dict[str, Any], ttl: str | None = None) -> bool:
    """The write that dates `read` (the successful request of its probe and prefix at its observed write, `_written`:
    the planned write, or a later request that wrote the entry again) billed all of it in the `ttl` tier (by default
    the read's own) and reached its breakpoint (`_reached`): only then is the entry whose age `read` gives the one the
    step was meant to write, comparable with another arm's. An earlier qualifying write does not do: the entry `read`
    met is the later one."""
    w = _written(read)
    return w is not None and any(
        r["probe"] == read["probe"]
        and r["prefix_key"] == read["prefix_key"]
        and "error" not in r
        and abs(r["actual_ts"] - w["actual_ts"]) < 1e-6
        and _billed_in(r, ttl or read["ttl"])
        and _reached(r, rows)
        for r in rows
    )


def _unprepared(rows: list[dict[str, Any]]) -> str | None:
    """Why an S3 arm's entries were not prepared as planned, or None: its separate short write must have written its
    whole prefix, and its long write must have read that whole entry and written the rest up to its own breakpoint,
    each write billed in its step's TTL tier.
    A long write that wrote both boundaries after the short write failed leaves entries of another history (written
    together, not by separate writes), so the trial and its control no longer differ only by the early read. S4 never
    writes the short prefix on its own, and S2 has one prefix: neither is checked here."""
    if not rows or rows[0]["scenario"] != "S3":
        return None
    writes = [r for r in rows if r["action"] == "write" and "error" not in r and not r.get("retry")]
    short = [r for r in writes if "+" not in r["prefix_key"] and _billed_in(r, r["ttl"]) and _reached(r, rows)]
    if not short:
        return "its separate short write was not observed to write its whole prefix in its TTL tier"
    left = short[0]["usage"]["cached"] + short[0]["usage"]["written"]
    if not any(
        "+" in r["prefix_key"] and _reached(r, rows) and _billed_in(r, r["ttl"]) and r["usage"]["cached"] >= left
        for r in writes
    ):
        return (
            "its long write was not observed to read the whole short entry and write the rest up to its breakpoint "
            "in its TTL tier"
        )
    return None


def _verdict(what: str, end: int, trial: list[dict], control: list[dict]) -> tuple[str, str]:
    """One end point of an extension trial: (`extends`, `same`, `gone` or `unknown`, what was observed).

    `trial` holds every record of the probe with the early read, `control` those of the probe without it; both have
    the same writes on their own salt, so nothing but the early read happens to either entry before its terminal read.
    That holds only when each arm's original write of the tested prefix was recorded as billed and no request of
    either arm was sent again after an interrupted attempt (a lost request may have read or rewritten an entry).
    """
    ttl = _ttl_hours("12h")
    at = f"end point {end:g} h"
    if any(r.get("retry") for r in trial + control):
        return "unknown", f"{at}: a request of the trial or its control was sent again after an interrupted attempt."
    trial, control = [r for r in trial if "error" not in r], [r for r in control if "error" not in r]
    early = [r for r in trial if r["action"] == "read" and _planned_h(r) == EARLY_READ_H]
    term = [r for r in trial if r["action"] == "read" and _planned_h(r) == end]
    ctl = [r for r in control if r["action"] == "read" and _planned_h(r) == end]
    if not early or not early[0]["usage"]["cached"]:
        return "unknown", f"{at}: the {what} did not hit (or failed): cannot tell."
    e = early[0]
    if not term:
        return "unknown", f"{at}: the terminal read failed or did not run."
    t = term[0]
    if not _wrote(trial, t):
        return (
            "unknown",
            f"{at}: no write of the tested prefix billed in the 12h tier that reached its breakpoint was recorded for "
            "the trial.",
        )
    if why := _unprepared(trial):
        return "unknown", f"{at}: in the trial {why}, so its entries are not those the plan compares."
    if e["usage"]["written"] and e["prefix_key"] == t["prefix_key"]:
        return "unknown", f"{at}: the {what} wrote the entry again; the terminal read does not see the original write."
    if _state(e, trial) == "partial":
        return (
            "unknown",
            f"{at}: the {what} is not shown to have read its whole entry ({_cover(e, trial)}): cannot tell.",
        )
    seen = f"after the {what} [{_hit(e)}] the terminal read at {_h(t)} was [{_hit(t)}]"
    # Every age and interval below is the range the call boundaries allow; an inference must hold across all of it.
    state, (t_lo, t_hi) = _state(t, trial), _ages(t)
    # the tested entry's age when the early read did its work
    touched = _between(_written(t), e)[1]
    if e["prefix_key"] != t["prefix_key"] and touched >= ttl and state != "full":
        # the early read hit another entry and the terminal read did not hit the whole tested one: whether the tested
        # entry still lived when the other one was touched is unobserved (a terminal full hit would show that it did)
        return "unknown", (
            f"{at}: {seen}; the {what} went out at {e['actual_utc']}, up to {round(touched, 2):g} h after the tested "
            "entry's observed write, past the documented minimum, so that entry may already have been gone when the "
            "read touched another one: cannot tell."
        )
    if state == "partial":
        return "unknown", (
            f"{at}: {seen} ({_cover(t, trial)}): it is not shown to have read the whole entry, which shows neither a "
            "live nor a gone entry: cannot tell."
        )
    if t_hi < ttl:
        return "unknown", f"{at}: {seen}, within the minimum TTL."
    if t_lo < ttl:
        return "unknown", f"{at}: {seen}, at an age that may lie within the minimum TTL."
    if state == "none":
        # between the two dispatches: in S3 the ages of e and t count from different writes
        if (after := _between(e, t))[1] < ttl:
            return "gone", (
                f"{at}: {seen}: the entry was gone {_range_h(*after)} h after the read, less than the minimum TTL: "
                "the read did not restart a full TTL (the entry may still have outlived its original write)."
            )
        return "unknown", f"{at}: {seen}, a full minimum TTL after the read: consistent with and without extension."
    if touched >= ttl:
        # the entry may have lived past the minimum unread, so its later hit is not shown to follow from the read
        return "unknown", (
            f"{at}: {seen}; the {what} went out at {e['actual_utc']}, up to {round(touched, 2):g} h after the tested "
            "entry's observed write, past the documented minimum, so the entry may have outlived its control before "
            "it was read: cannot tell."
        )
    if not ctl:
        return "unknown", f"{at}: {seen}; its control read failed or did not run."
    c = ctl[0]
    if not _wrote(control, c):
        return (
            "unknown",
            f"{at}: {seen}; no write of the tested prefix billed in the 12h tier that reached its breakpoint was "
            "recorded for the control.",
        )
    if why := _unprepared(control):
        return "unknown", f"{at}: {seen}; in the control {why}, so it is not a control of the same writes."
    seen += f"; the control without the {what} was [{_hit(c)}] at {_h(c)}"
    c_lo, c_hi = _ages(c)
    gap = (t_lo - c_hi, t_hi - c_lo)  # how much older the trial's hit was than the control
    c_state = _state(c, control)
    if c_state == "partial":
        return "unknown", f"{at}: {seen} ({_cover(c, control)}): the control is not shown to have read its whole entry."
    if c_state == "full":
        if not -COMPARABLE_H <= gap[0] <= gap[1] <= COMPARABLE_H:
            return "unknown", f"{at}: {seen}: possibly more than {COMPARABLE_H:g} h apart, not comparable."
        return "same", f"{at}: {seen}: the control lived as long."
    if not 0 <= gap[0] <= gap[1] <= COMPARABLE_H:  # a control that missed later than the trial hit fits one lifetime
        return "unknown", (
            f"{at}: {seen}: a control miss counts only at the trial's age or up to {COMPARABLE_H:g} h before it, "
            "across the call boundaries of both writes and both reads."
        )
    after = _between(e, t)  # how long after the read the trial's entry was still whole
    return "extends", (
        f"{at}: {seen}: only the entry that was read lived: it was whole {_range_h(t_lo, t_hi)} h after its write and "
        f"{_range_h(*after)} h after the read, its control gone {_range_h(c_lo, c_hi)} h after its write. This bounds "
        "how long the entry survived the read from below; it does not show how long a read extends an entry."
    )


def _extension(what: str, trials: dict[int, tuple[list[dict], list[dict]]], same_entry: bool = True) -> list[str]:
    """Whether the early read (planned at 11 h) kept an entry alive past the minimum TTL, from independent trials.

    Extension is supported only when, at some end point, the trial's terminal read hit its whole entry past the minimum
    TTL while its control, read at a comparable actual age, did not, and no end point contradicts it: an entry that
    simply lives longer than the minimum would make the control hit too. Each such contrast gives the observed
    survival interval (the hit's age after its write and after the read, the control's age at its miss), a lower
    bound on survival after the read; no end point decides whether a read restarts the full TTL
    (`cache_read_extends_ttl = true`): a hit can come from an entry that lives longer by itself or a refresh shorter
    than the TTL. A trial miss less than the minimum after the read bounds survival at that end point and rules out a
    full restart. When the early read is not a read of the whole tested entry (`same_entry` false: the short read of
    S3 and S4 B), such a miss shows only that this read did not keep the tested entry alive, and says nothing about
    `cache_read_extends_ttl`, which concerns a read of the whole entry (S2 tests it).
    """
    verdicts = [_verdict(what, end, *trials[end]) for end in EXTENSION_ENDS]
    kinds = {k for k, _ in verdicts}
    caveat = "one trial per end point cannot exclude entries that simply live different lengths"
    if "extends" in kinds and not kinds & {"same", "gone"}:
        summary = (
            f"The {what} supports extension: after it the entry outlived a control of the same writes at a comparable "
            "age (the survival interval is in the end point's line). Whether a read restarts the full TTL is not "
            "decided by these end points, so they give no ground to change `cache_read_extends_ttl` from its default "
            f"`false` ({caveat})."
        )
    elif "gone" in kinds and not kinds & {"extends"} and not same_entry:
        summary = (
            f"The {what} did not keep the tested entry alive a full TTL: a trial entry was gone less than the minimum "
            "TTL after the read. That read was of the short prefix, not of the whole tested entry, so this says "
            "nothing about `cache_read_extends_ttl`, which concerns a read of the whole entry (S2 tests it)."
        )
    elif "gone" in kinds and not kinds & {"extends"}:
        summary = (
            f"The {what} did not restart a full TTL: a trial entry was gone less than the minimum TTL after the read, "
            "so keep `cache_read_extends_ttl = false`."
        )
    elif "same" in kinds and not kinds & {"extends"}:
        summary = f"A control without the {what} lived as long: this does not show that a read extends the entry."
    else:
        summary = (
            "Extension is inconclusive (insufficient data): no end point compares a trial whose terminal read hit "
            "past the minimum TTL with a control that missed at a comparable age, or the end points disagree."
        )
    return [line for _, line in verdicts] + [summary]


def _trial_reads(records: list[dict[str, Any]], trial: str, control: str) -> dict[int, tuple[list, list]]:
    return {
        end: (
            [r for r in records if r["probe"] == f"{trial}-{end}h"],
            [r for r in records if r["probe"] == f"{control}-{end}h"],
        )
        for end in EXTENSION_ENDS
    }


def _arms(records: list[dict[str, Any]], sid: str) -> list[str]:
    out = []
    agree: list[bool] = []
    states: set[bool] = set()  # whether the long entry lived, at each counted pair
    for t in CANARY_TS:
        probe = f"{sid}A-{t:g}h"
        rows = [r for r in records if r["probe"] == probe]
        reads = _rows(rows, action="read")
        short = [r for r in reads if "+" not in r["prefix_key"]]
        long = [r for r in reads if "+" in r["prefix_key"]]
        if not (short and long):
            out.append(f"A, planned {t:g} h: no pair (a read failed or did not run).")
            continue
        s, lg = short[0], long[0]
        s_state, l_state = _state(s, rows), _state(lg, rows)  # the long entry lives only if all of it was read
        same = s_state == l_state
        partial = [
            f"the {k} read is not shown to have taken its whole entry ({_cover(r, rows)})"
            for k, r, st in (("short", s, s_state), ("long", lg, l_state))
            if st == "partial"
        ]
        # the widest distance the two requests' call boundaries allow between what they saw, unrounded
        apart = max(abs(lg["actual_ts"] - s["actual_ts"]), _done(lg) - s["actual_ts"], _done(s) - lg["actual_ts"])
        unprepared = _unprepared(rows)  # S3: two separate writes, the long one reading the short entry
        # The pair is sequential: a write by the first read may have displaced the entry the second then met, so the
        # second shows only what it saw, not the state before the pair. A short write can only remove the long
        # entry, never create it, so a whole long read after it still shows a live long entry.
        first, second = sorted((s, lg), key=lambda r: r["actual_ts"])
        displaced = (
            f"the {'short' if first is s else 'long'} read, sent first, wrote {first['usage']['written']:,} tokens, "
            f"which may have displaced the entry the {'long' if first is s else 'short'} read then met, so the pair "
            "does not show the state of both entries before it"
            if first["usage"]["written"] and not (first is s and l_state == "full")
            else None
        )
        why = (
            "a request of the probe was sent again after an interrupted attempt"
            if any(r.get("retry") for r in rows)
            else "no original write billed in its TTL tier that reached its breakpoint was recorded"
            if not (_wrote(rows, lg) and (sid == "S4" or _wrote(rows, s)))  # S4 never writes the short prefix alone
            else f"{unprepared}, so the probe's entries are not those the plan pairs"
            if unprepared
            else "; ".join(partial)
            if partial
            else f"the reads ran up to {apart:.0f} s apart, more than {PAIR_SECONDS} s"
            if apart > PAIR_SECONDS
            else displaced
        )
        if why is None:
            agree.append(same)
            states.add(l_state == "full")
        out.append(
            f"A, planned {t:g} h, short read at {s['actual_utc']} ({_h(s)} after its write), long read at "
            f"{lg['actual_utc']} ({_h(lg)}): short [{_hit(s)}, cached {s['usage']['cached']:,} of "
            f"{s['usage']['input']:,}], long [{_hit(lg)}, cached {lg['usage']['cached']:,} of "
            f"{lg['usage']['input']:,}]: "
            + (
                "a read is not shown to have taken its whole entry"
                if partial
                else f"agree (both {'live' if l_state == 'full' else 'gone'})"
                if same
                else "disagree"
            )
            + (f" (not counted: {why})." if why else ".")
        )
    counted = f"{len(agree)} of {len(CANARY_TS)} scheduled pairs are complete and valid"
    if not agree:
        out.append(f"A: {counted}: insufficient data, the canary is not tested.")
    elif not all(agree):
        out.append(
            f"A: {counted}; the canary disagreed at least once, so a short request cannot tell whether the "
            "long entry lives."
        )
    elif len(agree) == len(CANARY_TS) and states == {True, False}:
        out.append(
            f"A: {counted}; the short canary agreed with the long prefix at every T, with the long entry live at "
            "some and gone at others, so a small request could stand in for checking a large entry."
        )
    elif len(agree) == len(CANARY_TS):
        state = "live" if True in states else "gone"
        out.append(
            f"A: {counted}; the canary agreed at each of them, but the long entry was {state} at every pair: "
            f"agreement on one state does not show that a short request detects the other, so it is no stand-in."
        )
    else:
        out.append(
            f"A: {counted}; the canary agreed at each of them, but with pairs missing this is insufficient data "
            "for a stand-in."
        )
    for end in EXTENSION_ENDS:
        for probe in (f"{sid}B-{end}h", f"{sid}B-ctl-{end}h"):
            for r in _rows(records, probe=probe, action="read"):
                kind = "long" if "+" in r["prefix_key"] else "short"
                out.append(f"B: {kind} read at {_h(r)} after the write ({probe}): {_hit(r)}.")
    trials = _trial_reads(records, f"{sid}B", f"{sid}B-ctl")
    out += ["B: " + line for line in _extension("short read at 11 h", trials, same_entry=False)]
    return out


def _live_prewarm(rows: list[dict[str, Any]]) -> list[str]:
    """What the S5-live prewarm did, judged from its usage and the observed write before it, not from its plan."""
    probe = [r for r in rows if r["probe"] == "S5-live"]
    out = []
    for pw in [r for r in probe if r["action"] == "prewarm" and "error" not in r]:
        u = pw["usage"]
        # the latest earlier write dates the entry the prewarm met; it must itself be a whole write billed at 12h
        writes = [r for r in probe if "error" not in r and r["usage"]["written"] and r["actual_ts"] < pw["actual_ts"]]
        last = max(writes, key=lambda r: r["actual_ts"], default=None)
        head = f"S5-live prewarm [{_hit(pw)}]"
        if any((r.get("retry") or r.get("cost_estimated")) and r["actual_ts"] <= pw["actual_ts"] for r in probe):
            out.append(f"{head}: a request of the probe was lost before it, so the entry it met is unknown.")
            continue
        if last is None or not (_billed_in(last, "12h") and _reached(last, probe)):
            out.append(
                f"{head}: the latest earlier write was not observed, or did not reach its breakpoint or bill all of it "
                "in the 12h tier, so it says nothing about a live entry."
            )
            continue
        lo, hi = _between(last, pw)  # from that write's call boundaries
        since = f"{_range_h(lo, hi)} h after the observed write"
        state, ttl = _state(pw, probe), _ttl_hours("12h")
        if state == "full" and not u["written"]:
            out.append(f"{head}, {since}: on a live entry it read the entry and wrote nothing.")
        elif state == "full":
            out.append(f"{head}, {since}: it read the whole entry and wrote {u['written']:,} more tokens.")
        elif state == "partial":
            out.append(
                f"{head}, {since}: it is not shown to have read the whole entry ({_cover(pw, probe)}), so this says "
                "nothing about a prewarm on a whole live entry."
            )
        elif u["written"] and not _reached(pw, probe):
            out.append(
                f"{head}, {since}: it wrote {u['written']:,} tokens but is not shown to have reached its breakpoint "
                f"({_cover(pw, probe)}): a partial write, which does not show that it wrote the entry again."
            )
        elif u["written"] and hi >= ttl:
            past = "past" if lo >= ttl else "possibly past"
            out.append(
                f"{head}, {since}, {past} the documented 12h minimum: the entry was gone (it may simply have expired) "
                "and the prewarm wrote a new one, so this says nothing about a prewarm on a live entry."
            )
        elif u["written"]:
            out.append(f"{head}, {since}, within the documented minimum: it found no entry and wrote it again.")
        else:
            out.append(f"{head}, {since}: it neither read nor wrote the cache.")
    return out


def _prewarm(records: list[dict[str, Any]]) -> list[str]:
    """Each S5 prewarm read against the S1 55k read of the same planned delay (live jitter keeps the pair), judged
    on both actual ages, each the range the call boundaries allow: a hit of the whole entry and a miss differ only
    when the entry that hit was at least as old as the one that missed across those ranges; otherwise one shared
    lifetime between the two ages explains both. A read not shown to have taken its whole entry is not counted."""
    out, kinds = [], []
    for d in PREWARM_DELAYS:
        pw = _rows(records, probe=f"S5-prewarm-{d:g}h", action="read")
        c = _rows(records, probe=f"S1-55k-{d:g}h", action="read")
        if not (pw and c):
            out.append(f"planned {d:g}h: no pair (a read failed or did not run).")
            continue
        pw, c = pw[0], c[0]
        line = (
            f"planned {d:g}h: prewarmed entry read at {_h(pw)} [{_hit(pw)}], "
            f"normal write (S1, 55k) read at {_h(c)} [{_hit(c)}]"
        )
        states = {id(r): _state(r, records) for r in (pw, c)}
        hit, miss = (pw, c) if states[id(pw)] == "full" else (c, pw)
        if any(r.get("retry") for r in records if r["probe"] in (pw["probe"], c["probe"])):
            kind, line = "unusable", line + " (not counted: a request was sent again after an interrupted attempt)."
        elif not (_wrote(records, pw, "12h") and _wrote(records, c, "12h")) or _ages(pw) is None or _ages(c) is None:
            kind, line = (
                "unusable",
                line
                + " (not counted: no original write billed in the 12h tier that reached its breakpoint was recorded).",
            )
        elif partial := [r for r in (pw, c) if states[id(r)] == "partial"]:
            kind, line = (
                "unusable",
                line
                + (
                    " (not counted: a read is not shown to have taken its whole entry: "
                    + "; ".join(f"{r['probe']} {_cover(r, records)}" for r in partial)
                    + ")."
                ),
            )
        elif states[id(pw)] == states[id(c)]:
            # the same outcome counts only when the two ages are comparable across all the call boundaries allow
            lo, hi = _ages(pw)[0] - _ages(c)[1], _ages(pw)[1] - _ages(c)[0]
            if -COMPARABLE_H <= lo and hi <= COMPARABLE_H:
                kind, line = "agree", line + ": agree."
            else:
                kind, line = (
                    "unusable",
                    line + f" (not counted: the same outcome possibly more than {COMPARABLE_H:g} h apart).",
                )
        elif _ages(hit)[0] >= _ages(miss)[1]:
            kind, line = "differ", line + ": the older entry lived and the younger did not, so their lifetimes differ."
        else:
            kind, line = (
                "shared",
                line + f": inconclusive, one lifetime between {_h(hit)} and {_h(miss)} explains both.",
            )
        kinds.append(kind)
        out.append(line)
    n, total = kinds.count("agree"), len(PREWARM_DELAYS)
    if "differ" in kinds:
        out.append(
            f"Prewarmed entries did not match normal writes: their lifetimes differ at {kinds.count('differ')} of "
            f"{total} planned delays."
        )
    elif n == total:
        out.append(f"Prewarmed entries matched normal writes at all {total} planned delays.")
    else:
        out.append(
            f"Prewarm comparison inconclusive (insufficient data): {n} of {total} planned delays agree; the others "
            "have no pair, lack usable evidence, or differ in a way one shared lifetime explains."
        )
    return out


def implications(scenario: str, rows: list[dict[str, Any]], records: list[dict[str, Any]] | None = None) -> list[str]:
    """Plain statements derived from the records; no number in them is typed by hand."""
    records = rows if records is None else records
    _mark_lost(records)
    if rows is not records:
        _mark_lost(rows)
    ok = [r for r in rows if "error" not in r]
    out = []
    errors = len(rows) - len(ok)
    if errors:
        out.append(f"{errors} requests failed; their rows show the error.")
    if scenario == "S1":
        for size in sorted({r["prefix_tokens"] for r in ok}):
            reads = [r for r in ok if r["prefix_tokens"] == size and r["action"] == "read"]
            out += _lifetime(reads, "12h", f"~{size:,} tokens", rows)
    elif scenario == "S2":
        out += [f"read at {_h(r)} after the write ({r['probe']}): {_hit(r)}." for r in ok if r["action"] == "read"]
        out += _extension("read at 11 h", _trial_reads(rows, "S2", "S2-ctl"))
    elif scenario in ("S3", "S4"):
        out += _arms(rows, scenario)
    elif scenario == "S5":
        for r in ok:
            if r["action"] == "prewarm":
                out.append(
                    f"{r['probe']} prewarm: cached {r['usage']['cached']:,}, written {r['usage']['written']:,}, "
                    f"output {r['usage']['output']:,}, cost ${r['cost_usd']:.6f}."
                )
            elif r["action"] == "read":
                out.append(f"{r['probe']} read at {_h(r)} after the prewarm or write: {_hit(r)}.")
        out += _live_prewarm(rows)
        out += _prewarm(records)
    elif scenario == "S6":
        # From a replayed request, or one that failed after it may have reached the provider, on, the entry a tail
        # reads may come from a lost write: its age, and so what its usage says about the tail, is unknown.
        lost = [r["actual_ts"] for r in rows if r.get("retry") or r.get("cost_estimated")]
        for r in ok:
            if r["action"] != "tail":
                continue
            u, ages, state = r["usage"], _ages(r), _state(r, rows)
            ttl, (cover, _) = _ttl_hours("12h"), _coverage(r, rows)
            out.append(
                f"tail at {_h(r)}: cached {u['cached']:,}, written {u['written']:,}, uncached {r['uncached']:,}, "
                f"cost ${r['cost_usd']:.6f}: "
                + (
                    "a request of the probe was replayed after an interrupted attempt, or failed after it may have "
                    "reached the provider, at or before this one, so the entry it read may come from a lost write: "
                    "this cannot show whether a tail bills the prefix again."
                    if any(ts <= r["actual_ts"] for ts in lost)
                    else "the write that dates the entry it met (the latest of the prefix) was not observed, or did "
                    "not reach its breakpoint or bill all of it in the 12h tier, so this cannot show whether a tail "
                    "bills the prefix again."
                    if ages is None or not _wrote(_before(r, rows), r, "12h")
                    else f"it is not shown to have read the whole prefix ({_cover(r, rows)}), so this cannot show "
                    "whether a tail bills the prefix again."
                    if state == "partial" or cover is None  # None: its usage contradicts the count
                    else "the prefix was not billed again as a write and the tail was billed as ordinary input."
                    if state == "full" and not u["written"]
                    else f"the whole prefix was read and {u['written']:,} more tokens were written after it."
                    if state == "full"
                    else "nothing was read from or written to the cache."
                    if not u["written"]
                    else f"it wrote {u['written']:,} tokens and did not reach the {cover:,} tokens counted up to its "
                    "breakpoint: a partial write, which does not show that a tail bills the whole prefix again."
                    if not _reached(r, rows)  # `cover` is never None here: the write that reached it measures it
                    else f"the prefix was written again {_h(r)} after its observed write, "
                    f"{'past' if ages[0] >= ttl else 'possibly past'} the documented 12h minimum: it may simply have "
                    "expired, so this does not show that appending a tail bills it again."
                    if ages[1] >= ttl
                    else "the prefix was billed again as a write within the documented minimum."
                )
            )
    elif scenario == "S7":
        parallel = [r for r in ok if r["action"] == "parallel"]
        sent = [r for r in rows if r["action"] == "parallel"]
        writes = sum(1 for r in parallel if r["usage"]["written"])
        reads = sum(1 for r in parallel if r["usage"]["cached"])
        if any(r.get("retry") for r in sent):
            out.append(
                "The parallel step was sent again after an interrupted attempt that may have written the entry: "
                "the counts below need not describe a cold start."
            )
        if not parallel:
            out.append(f"None of the {len(sent)} parallel cold requests succeeded: nothing was measured.")
        else:
            out.append(
                f"{writes} of {len(parallel)} successful parallel cold requests billed a write; {reads} read from the "
                f"cache; {len(sent) - len(parallel)} of {len(sent)} copies failed."
            )
        if sent and all("sent_ts" in r and "done_ts" in r for r in sent):
            # Two copies overlapped only when their spans share an interval of positive duration and were apart only
            # when one returned strictly before the other went out; equal, touching or zero-length spans cannot tell.
            def pair(r: dict[str, Any], o: dict[str, Any]) -> bool | None:
                if min(r["done_ts"], o["done_ts"]) - max(r["sent_ts"], o["sent_ts"]) > 0:  # a shared interval
                    return True
                return False if r["done_ts"] < o["sent_ts"] or o["done_ts"] < r["sent_ts"] else None

            each = [[pair(r, o) for o in sent if o is not r] for r in sent]
            overlapped = sum(all(x is True for x in xs) for xs in each)
            apart = sum(False in xs for xs in each)
            unknown = len(sent) - overlapped - apart
            out.append(
                f"{overlapped} of {len(sent)} copies overlapped every other copy in time, {apart} did not overlap at "
                f"least one other, and for {unknown} it is unknown (equal, touching or zero-length spans share no "
                "measurable interval); the send and return times are in the table."
            )
        elif sent:
            out.append(
                "Whether the copies overlapped in time is unknown: their send and return times were not recorded."
            )
        out.append(
            "The usage reports billed writes and reads only; it does not show how the provider handled the "
            "concurrent requests."
        )
    elif scenario == "S8":
        reads = [r for r in ok if r["action"] == "read" and r["ttl"] == "30m"]
        if reads:
            out += _lifetime(reads, "30m", "30m tier, ~5,000 tokens", rows)
        for r in ok:
            if r["probe"] == "S8-long":
                tier = "long-prompt tier" if r.get("tier") == "long" else "standard tier"
                out.append(
                    f"S8-long {r['action']}: input {r['usage']['input']:,} tokens (cached {r['usage']['cached']:,}, "
                    f"written {r['usage']['written']:,}, output {r['usage']['output']:,}); estimated at the {tier} "
                    f"(above {provider.LONG_PROMPT_THRESHOLD:,} input tokens: {provider.LONG_PROMPT_MULTIPLIERS[0]:g}x "
                    f"input, {provider.LONG_PROMPT_MULTIPLIERS[1]:g}x output): ${r['cost_usd']:.6f}. Compare with the "
                    "provider's usage dashboard; the API reports tokens, not cost."
                )
    return out


def write_report(run_dir: Path, state: dict[str, Any]) -> Path:
    journal = reconcile(load_journal(run_dir))
    records = journal.records
    _mark_lost(records)
    dry = bool(state.get("dry_run"))
    title = "Cache research report" + (" (DRY RUN against the fake client: not provider data)" if dry else "")
    text = reporting.header(
        title,
        {
            "Run started (UTC)": _iso(state["start"]),
            "Mode": "dry run (fake client, virtual clock)" if dry else "live",
            "Model": state["model"],
            "Run id": state["run_id"],
            "Spent (estimate)": f"${journal.spent:.6f}",
        },
    )
    if state.get("stopped"):
        text += f"**Stopped early:** {state['stopped']}\n\n"
    total, done = len(state["steps"]), len(state["done"])
    text += f"Steps done: {done} of {total}.\n\n"
    for sid, description in SCENARIOS.items():
        rows = [r for r in records if r["scenario"] == sid]
        if not rows and not any(s["scenario"] == sid for s in state["steps"]):
            continue
        text += f"## {sid}\n\n{description}\n\n"
        if not rows:
            text += "No records yet.\n\n"
            continue
        text += (
            "| probe | action | ttl | breakpoints | planned (UTC) | actual (UTC) | h after write | result | input | "
            "cached | written | output | cost $ |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        )
        for r in rows:
            u = r.get("usage", {})
            cost = f"{r['cost_usd']:.6f}" if r.get("cost_usd") is not None else "n/a"
            cost += " (long tier)" if r.get("tier") == "long" else ""
            cost += " (estimate: billing unknown)" if r.get("cost_estimated") else ""
            age = _age_text(r) or "n/a"
            if r.get("after_lost") and age != "n/a":
                age += " (from the last observed write; a lost attempt may have written later)"
            actual = r["actual_utc"]
            if "sent_ts" in r and "done_ts" in r:  # the request's own span, to the millisecond
                actual += f" (sent {_iso_ms(r['sent_ts'])}, returned {_iso_ms(r['done_ts'])})"
            result = _hit(r) + (" (replayed after an interrupted attempt)" if r.get("retry") else "")
            text += (
                f"| {r['probe']} | {r['action']} | {r['ttl']} | {r.get('breakpoints', '')} | {r['planned_utc']} | "
                f"{actual} | {age} | {result} | {u.get('input', '')} | "
                f"{u.get('cached', '')} | {u.get('written', '')} | {u.get('output', '')} | {cost} |\n"
            )
        text += (
            "\nWhat was measured and what it implies:\n\n"
            + "".join(f"- {line}\n" for line in implications(sid, rows, records))
            + "\n"
        )
    report = run_dir / "REPORT.md"
    report.write_text(text)
    return report


# --- smoke -------------------------------------------------------------------------------------------------------


def smoke(runner: Runner, run_id: str) -> dict[str, Any]:
    """One small write and read, one prewarm, and the lowest accepted reasoning effort; every call is guarded."""
    out: dict[str, Any] = {"model": runner.model, "requests": {}, "stopped": None}

    def step(name: str, probe: str, action: str) -> dict[str, Any]:
        req = runner.request(run_id, {"action": action, "ttl": "12h", "probe": probe, "prefix": [[probe, 2_000]]})
        result = runner.call(req, runner.guard(req, 1, f"smoke request `{name}`"))
        out["requests"][name] = result | {
            "breakpoint_tokens": provider.prefix_tokens(runner.client, req, runner.api_key)
        }
        return out["requests"][name]

    def u(r: dict[str, Any], key: str) -> int:
        return r.get("usage", {}).get(key, 0)

    try:
        write, read = step("write", "smoke", "write"), step("read", "smoke", "read")
        pw, pw_read = step("prewarm", "smoke-pw", "prewarm"), step("read_after_prewarm", "smoke-pw", "read")
        accepted = None
        for effort in ("none", "minimal", "low", "medium"):
            req = provider.build_request(
                model=runner.model, prefix="Say OK.", tail=["OK?"], ttl="30m", effort=effort, structured=False
            )
            req["max_output_tokens"] = MAX_OUTPUT_TOKENS
            if "error" not in runner.call(req, runner.guard(req, 1, f"smoke effort probe `{effort}`")):
                accepted = effort
                break
    except GuardStop as e:
        out["stopped"] = str(e)
        out["checks"] = {}
        out["spent_usd"] = runner.spent
        return out
    out["checks"] = {
        "ttl 12h accepted and reported as ttl_12h_tokens": "error" not in write and u(write, "written_12h") > 0,
        "cached_tokens reports the read": u(read, "cached") > 0,
        "cache_write_tokens reports the write": u(write, "written") > 0,
        "prewarm accepted, writes without output": "error" not in pw and u(pw, "written") > 0 and u(pw, "output") == 0,
        "a read after prewarm hits": u(pw_read, "cached") > 0,
        # without this, the run's report can certify no whole prefix (see _reached)
        "the write reaches the provider's count of its request up to its breakpoint": _reached(write),
    }
    out["lowest_reasoning_effort_accepted"] = accepted
    out["spent_usd"] = runner.spent
    return out


# --- entry point -------------------------------------------------------------------------------------------------


class VirtualClock:
    def __init__(self, now: float):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(seconds, 0.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, help="run directory; an existing one is resumed")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--max-usd", type=float, default=10.0, help="stop before the estimated spend exceeds this")
    ap.add_argument("--scenarios", default=",".join(SCENARIOS), help="comma-separated subset, e.g. S1,S7")
    ap.add_argument("--smoke", action="store_true", help="one small write and read; check the provider facts")
    ap.add_argument("--dry-run", action="store_true", help="run against the fake client with a virtual clock")
    args = ap.parse_args(argv)

    if args.dry_run:
        vclock = VirtualClock(time.time())
        # The fake honours no max_output_tokens: a short fixed answer keeps its output under the cap.
        client: Any = FakeClient(clock=vclock, delay=0.01, answer=lambda request: {"answer": "OK"})
        clock, sleep, api_key = vclock, vclock.sleep, None
    else:
        api_key = os.environ.get("CAG_MCP_API_KEY") or os.environ.get("OPENAI_API_KEY")
        url = os.environ.get("CAG_MCP_URL", "https://api.openai.com/v1")
        try:
            client = provider.make_client("openai", api_key, url, retries=0)  # one attempt per reserved request
        except provider.ProviderError as e:
            print(e, file=sys.stderr)
            return 1
        clock, sleep = time.time, time.sleep

    run_dir = args.run_dir or HERE / "runs" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    try:
        runner = Runner(run_dir, client, args.model, args.max_usd, clock, sleep, api_key, args.dry_run)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    if args.smoke:
        result = smoke(runner, uuid.uuid4().hex[:12])
        result["dry_run"] = args.dry_run
        result["when"] = reporting.utc_now()
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "smoke.json").write_text(json.dumps(result, indent=1))
        if result["stopped"]:
            print(result["stopped"], file=sys.stderr)
            return 2
        for check, passed in result["checks"].items():
            print(f"{'PASS' if passed else 'FAIL'}  {check}")
        print(f"lowest reasoning effort accepted: {result['lowest_reasoning_effort_accepted']}")
        print(f"details: {run_dir / 'smoke.json'}")
        return 0 if all(result["checks"].values()) else 1

    if args.dry_run and runner.state_path.is_file():  # resume the virtual clock where the last run stopped
        start = json.loads(runner.state_path.read_text())["start"]
        vclock.now = max([start] + [r["actual_ts"] for r in load_records(run_dir)])
    try:
        code = runner.run(set(args.scenarios.split(",")))
    except ValueError as e:  # a resumed run of another model or mode
        print(e, file=sys.stderr)
        return 1
    print(f"report: {run_dir / 'REPORT.md'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
