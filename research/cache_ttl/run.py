"""Cache research harness: how long does the provider prompt cache really live? (PRD section 11)

    uv run research/cache_ttl/run.py --smoke             # one small write and read, checks the provider facts
    uv run research/cache_ttl/run.py                     # the ~26-hour schedule; restart the same command to resume
    uv run research/cache_ttl/run.py --dry-run           # the whole schedule against the fake client, in seconds

Every time point gets its own prefix, made unique by a salt at its very start, because a read may itself change
the lifetime. Every request sets its cache boundaries with explicit breakpoints. The schedule is persisted in the
run directory; on restart the finished steps and the spend are taken from records.jsonl, so a step whose record
was written is never sent again. Each record carries its planned and actual UTC time and the hours since the
actual write of the entry it reads. REPORT.md is regenerated from the records. `--max-usd` stops before the
worst-case estimate of the next request (input, tail, output cap, parallel copies, price tier) would exceed it,
in --smoke too; a model without known prices is refused.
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
SCENARIOS = {
    "S1": "Lifetime without reads: write, one read after a delay; prefix sizes 5k, 55k and 220k tokens",
    "S2": "Does a read extend a 12h entry: write, read at 11 h, then at 13 h and 23 h",
    "S3": "Canary: a 5k prefix and the same 5k plus 50k, written separately (the long write carries breakpoints at "
    "5k and 55k). A: at T ask the short prefix, then at once the long one, each with one breakpoint at its own end; "
    "do they agree? B: does a short read at 11 h extend the long entry (long reads at 13 h and 23 h)?",
    "S4": "As S3, but the long prefix is written in one piece (one breakpoint at 55k) and the short one is never "
    "written on its own. A: short and long reads at T; B: a short read at 11 h, long reads at 13 h and 23 h",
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

    add("S2", "S2", 0, "write", [["S2", 55_000]])
    for at in (11, 13, 23):
        add("S2", "S2", at, "read", [["S2", 55_000]])

    for sid, separate in (("S3", True), ("S4", False)):

        def write_pair(p: str, sid: str = sid, separate: bool = separate) -> tuple[list, list]:
            short, long = [[p, SHORT]], [[p, SHORT], [p + "+", LONG_EXTRA]]
            if separate:  # S3: the short prefix on its own, then the long one with breakpoints at both ends
                add(sid, p, 0, "write", short)
                add(sid, p, 0, "write", long, breaks=[1, 2])
            else:  # S4: the long prefix in one piece, the short one never written on its own
                add(sid, p, 0, "write", long)
            return short, long

        for t in (1, 6, 12.5, 18):
            p = f"{sid}A-{t:g}h"
            short, long = write_pair(p)
            add(sid, p, t, "read", short)
            add(sid, p, t, "read", long)
        short, long = write_pair(f"{sid}B")
        add(sid, f"{sid}B", 11, "read", short)
        for at in (13, 23):
            add(sid, f"{sid}B", at, "read", long)

    for delay in (1, 11, 12.5, 14):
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


def load_records(run_dir: Path) -> list[dict[str, Any]]:
    """Every complete record; a line cut off by a crash is left out."""
    path = run_dir / "records.jsonl"
    out = []
    for line in path.read_text().splitlines() if path.is_file() else []:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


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
        prices = provider.prices_for(self.model)
        if prices is None:
            raise ValueError(f"no known prices for model `{self.model}`: the --max-usd guard cannot estimate spend")
        self.prices = prices
        self.spent = 0.0

    @property
    def state_path(self) -> Path:
        return self.run_dir / "schedule.json"

    def load_or_create(self, scenarios: set[str]) -> dict[str, Any]:
        """The saved schedule, reconciled with the records: a step with a record is done and its cost is spent."""
        if self.state_path.is_file():
            state = json.loads(self.state_path.read_text())
            mode = {True: "a dry run", False: "a live run"}
            if state["model"] != self.model:
                raise ValueError(f"{self.run_dir} is a run of `{state['model']}`, not `{self.model}`")
            if bool(state.get("dry_run")) != self.dry_run:
                raise ValueError(f"{self.run_dir} is {mode[bool(state.get('dry_run'))]}; resume it the same way")
            records = load_records(self.run_dir)
            recorded = {r["step"] for r in records}
            state["done"] = [s["id"] for s in state["steps"] if s["id"] in recorded]
            state["spent_usd"] = sum(r.get("cost_usd") or 0.0 for r in records)
            self.spent = state["spent_usd"]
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

    def guard(self, req: dict[str, Any], n: int, label: str) -> None:
        est = self.estimate(req, n)
        if self.spent + est > self.max_usd:
            raise GuardStop(
                f"--max-usd guard: spent ${self.spent:.6f}, next {label} could cost ${est:.6f}, "
                f"limit ${self.max_usd:.6f}"
            )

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

    def call(self, req: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        try:
            response = provider.create(self.client, req, self.api_key)
        except provider.ProviderError as e:
            return {"error": str(e), "seconds": round(time.monotonic() - started, 3)}
        u = provider.usage_of(response)
        cost = provider.cost_usd(u, self.prices, req["prompt_cache_options"].get("ttl", "30m"))
        self.spent += cost
        return {
            "usage": {k: getattr(u, k) for k in ("input", "cached", "written", "written_30m", "written_12h", "output")},
            "uncached": u.uncached,
            "tier": "long" if provider.is_long(u.input) else "standard",
            "cost_usd": cost,
            "output_text": (getattr(response, "output_text", "") or "")[:40],
            "seconds": round(time.monotonic() - started, 3),
        }

    def run(self, scenarios: set[str]) -> int:
        state = self.load_or_create(scenarios)
        state["stopped"] = None
        records = load_records(self.run_dir)
        for step in state["steps"]:
            if step["id"] in state["done"]:
                continue
            planned = state["start"] + step["at"]
            if planned > self.clock():
                self.sleep(planned - self.clock())
            req = self.request(state["run_id"], step)
            try:
                self.guard(req, step["n"], f"step {step['id']}")
            except GuardStop as e:
                state["stopped"] = str(e)
                self.save(state)
                print(state["stopped"], file=sys.stderr)
                write_report(self.run_dir, state)
                return 2
            actual = self.clock()
            if step["action"] == "parallel":
                results: list[dict[str, Any]] = [{}] * step["n"]

                def one(i: int, results: list = results, req: dict = req) -> None:
                    results[i] = self.call(req)

                threads = [threading.Thread(target=one, args=(i,)) for i in range(step["n"])]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
            else:
                results = [self.call(req)]
            write_ts = _write_time(records, step, actual)
            new = [
                {
                    "step": step["id"],
                    "scenario": step["scenario"],
                    "probe": step["probe"],
                    "prefix_key": prefix_key(step),
                    "action": step["action"],
                    "ttl": step["ttl"],
                    "prefix_tokens": sum(tok for _, tok in step["prefix"]),
                    "breakpoints": step.get("breaks") or [len(step["prefix"])],
                    "planned_utc": _iso(planned),
                    "actual_utc": _iso(actual),
                    "actual_ts": actual,
                    "hours_after_start": round((actual - state["start"]) / H, 4),
                    "hours_after_write": round((actual - write_ts) / H, 4),
                    "replica": i,
                }
                | result
                for i, result in enumerate(results)
            ]
            with (self.run_dir / "records.jsonl").open("a") as f:
                f.write("".join(json.dumps(r) + "\n" for r in new))
            records += new
            self.checkpoint(state, step)
        write_report(self.run_dir, state)
        return 0


def _write_time(records: list[dict[str, Any]], step: dict[str, Any], now: float) -> float:
    """When the entry this step reads was written: the latest earlier request of the probe that billed a write of
    the same prefix (a read that missed writes the entry again), else of any prefix of the probe (S4 never writes
    the short prefix on its own), else now."""
    writes = [r for r in records if r["probe"] == step["probe"] and r.get("usage", {}).get("written")]
    same = [r for r in writes if r["prefix_key"] == prefix_key(step)]
    if step["action"] in ("write", "prewarm", "parallel") or not writes:
        return now
    return max(r["actual_ts"] for r in (same or writes))


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- the report --------------------------------------------------------------------------------------------------


def _hit(r: dict[str, Any]) -> str:
    if "error" in r:
        return "error"
    u = r["usage"]
    return ("read" if u["cached"] else "no read") + (", write" if u["written"] else "")


def _hours(rows: list[dict[str, Any]]) -> str:
    return ", ".join(f"{r['hours_after_write']:g} h" for r in rows) or "none"


def _ttl_hours(ttl: str) -> float:
    return provider.TTL_SECONDS[ttl] / H


def _rows(records: list[dict[str, Any]], **match: Any) -> list[dict[str, Any]]:
    return [r for r in records if "error" not in r and all(r.get(k) == v for k, v in match.items())]


def _lifetime(reads: list[dict[str, Any]], ttl: str, label: str) -> list[str]:
    hit = [r for r in reads if r["usage"]["cached"]]
    miss = [r for r in reads if not r["usage"]["cached"]]
    out = [f"{label}: reads that hit at {_hours(hit)} after the write; reads that missed at {_hours(miss)}."]
    early = [r for r in miss if r["hours_after_write"] < _ttl_hours(ttl)]
    late = [r for r in hit if r["hours_after_write"] >= _ttl_hours(ttl)]
    if early:
        out.append(
            f"A read missed before the documented {ttl} minimum ({_hours(early)}): entries can die early, so "
            "warm-up is worth studying for this size."
        )
    elif hit:
        out.append(f"No read missed before the documented {ttl} minimum: within it the server needs no warm-up.")
    if late:
        out.append(f"Reads hit past {ttl} ({_hours(late)}): the backend kept the entry longer than the minimum.")
    return out


def _arms(records: list[dict[str, Any]], sid: str) -> list[str]:
    out = []
    agree = []
    probes = {r["probe"]: r["hours_after_write"] for r in records if r["probe"].startswith(f"{sid}A-")}
    for probe in sorted(probes, key=lambda p: float(p.split("-")[1].removesuffix("h"))):
        reads = _rows(records, probe=probe, action="read")
        short = [r for r in reads if "+" not in r["prefix_key"]]
        long = [r for r in reads if "+" in r["prefix_key"]]
        if short and long:
            same = bool(short[0]["usage"]["cached"]) == bool(long[0]["usage"]["cached"])
            agree.append(same)
            out.append(
                f"A, T = {long[0]['hours_after_write']:g} h: short [{_hit(short[0])}], long [{_hit(long[0])}]: "
                f"{'agree' if same else 'disagree'}."
            )
    if agree:
        out.append(
            "A: the short canary agreed with the long prefix at every T, so a small request could stand in for "
            "checking a large entry."
            if all(agree)
            else "A: the canary disagreed at least once, so a short request cannot tell whether the long entry lives."
        )
    reads = _rows(records, probe=f"{sid}B", action="read")
    short = [r for r in reads if "+" not in r["prefix_key"]]
    long = [r for r in reads if "+" in r["prefix_key"]]
    if short:
        out.append(f"B: short read at {short[0]['hours_after_write']:g} h after the write: {_hit(short[0])}.")
    for r in long:
        out.append(f"B: long read at {r['hours_after_write']:g} h: {_hit(r)}.")
    late = [r for r in long if r["hours_after_write"] >= _ttl_hours(r["ttl"])]
    if late:
        out.append(
            "B: the long entry was read past its minimum TTL after a short read; compare with the S1 reads without "
            "a read in between before concluding that a short request keeps a long entry alive."
            if any(r["usage"]["cached"] for r in late)
            else "B: a short read did not keep the long entry alive past its minimum TTL."
        )
    return out


def implications(scenario: str, rows: list[dict[str, Any]], records: list[dict[str, Any]] | None = None) -> list[str]:
    """Plain statements derived from the records; no number in them is typed by hand."""
    records = rows if records is None else records
    ok = [r for r in rows if "error" not in r]
    out = []
    errors = len(rows) - len(ok)
    if errors:
        out.append(f"{errors} requests failed; their rows show the error.")
    if scenario == "S1":
        for size in sorted({r["prefix_tokens"] for r in ok}):
            reads = [r for r in ok if r["prefix_tokens"] == size and r["action"] == "read"]
            out += _lifetime(reads, "12h", f"~{size:,} tokens")
    elif scenario == "S2":
        reads = [r for r in ok if r["action"] == "read"]
        out += [f"read at {r['hours_after_write']:g} h after the write: {_hit(r)}." for r in reads]
        late = [r for r in reads if r["hours_after_write"] >= _ttl_hours("12h")]
        control = [
            r
            for r in _rows(records, scenario="S1", action="read", prefix_tokens=55_000)
            if r["hours_after_write"] >= _ttl_hours("12h")
        ]
        if late and any(r["usage"]["cached"] for r in late):
            if any(r["usage"]["cached"] for r in control):
                out.append(
                    "The entry was read past 12 h, but S1 also hit past 12 h without a read in between: this does "
                    "not show that a read extends a 12h entry."
                )
            else:
                out.append(
                    "The entry was read past 12 h after a read at 11 h, while S1 without a read missed past 12 h: "
                    "a read extends a 12h entry, so `cache_read_extends_ttl = true` predicts it and regular "
                    "questions keep the cache alive without warm-up."
                )
        elif late:
            out.append("The read at 11 h did not keep the entry past 12 h: keep `cache_read_extends_ttl = false`.")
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
                out.append(f"{r['probe']} read at {r['hours_after_write']:g} h after the prewarm or write: {_hit(r)}.")
        prewarm_reads = [r for r in ok if r["action"] == "read" and r["probe"].startswith("S5-prewarm")]
        control = {
            r["hours_after_write"]: bool(r["usage"]["cached"])
            for r in _rows(records, scenario="S1", action="read", prefix_tokens=55_000)
        }
        compared = [r for r in prewarm_reads if r["hours_after_write"] in control]
        if compared:
            same = all(bool(r["usage"]["cached"]) == control[r["hours_after_write"]] for r in compared)
            out.append(
                f"Prewarmed entries {'matched' if same else 'did not match'} normal writes (S1, 55k) at the same "
                "delays."
            )
    elif scenario == "S6":
        for r in ok:
            if r["action"] == "tail":
                u = r["usage"]
                out.append(
                    f"tail at {r['hours_after_write']:g} h: cached {u['cached']:,}, written {u['written']:,}, "
                    f"uncached {r['uncached']:,}: "
                    + (
                        "the prefix was not billed again as a write and the tail was billed as ordinary input."
                        if u["cached"] and not u["written"]
                        else "the prefix was billed again as a write."
                        if not u["cached"]
                        else "the prefix was read and something after it was written."
                    )
                )
    elif scenario == "S7":
        parallel = [r for r in ok if r["action"] == "parallel"]
        writes = sum(1 for r in parallel if r["usage"]["written"])
        out.append(f"{writes} of {len(parallel)} parallel cold requests billed a write.")
        out.append(
            "More than one write was billed: the server's cold-write lock is what prevents that cost."
            if writes > 1
            else "One write was billed: the provider itself serialized the cold start."
        )
    elif scenario == "S8":
        reads = [r for r in ok if r["action"] == "read" and r["ttl"] == "30m"]
        if reads:
            out += _lifetime(reads, "30m", "30m tier, ~5,000 tokens")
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
    records = load_records(run_dir)
    dry = bool(state.get("dry_run"))
    title = "Cache research report" + (" (DRY RUN against the fake client: not provider data)" if dry else "")
    text = reporting.header(
        title,
        {
            "Run started (UTC)": _iso(state["start"]),
            "Mode": "dry run (fake client, virtual clock)" if dry else "live",
            "Model": state["model"],
            "Run id": state["run_id"],
            "Spent (estimate)": f"${sum(r.get('cost_usd') or 0.0 for r in records):.6f}",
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
            text += (
                f"| {r['probe']} | {r['action']} | {r['ttl']} | {r.get('breakpoints', '')} | {r['planned_utc']} | "
                f"{r['actual_utc']} | {r['hours_after_write']:g} | {_hit(r)} | {u.get('input', '')} | "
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
        runner.guard(req, 1, f"smoke request `{name}`")
        out["requests"][name] = runner.call(req)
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
            runner.guard(req, 1, f"smoke effort probe `{effort}`")
            if "error" not in runner.call(req):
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
            client = provider.make_client("openai", api_key, url)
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
