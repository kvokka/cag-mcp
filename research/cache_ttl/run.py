"""Cache research harness: how long does the provider prompt cache really live? (PRD section 11)

    uv run research/cache_ttl/run.py --smoke             # one small write and read, checks the provider facts
    uv run research/cache_ttl/run.py                     # the ~26-hour schedule; restart the same command to resume
    uv run research/cache_ttl/run.py --dry-run           # the whole schedule against the fake client, in seconds

Every time point gets its own prefix, made unique by a salt at its very start, because a read may itself change
the lifetime. The schedule and every finished step are persisted in the run directory, so a restarted process
resumes where it stopped. Records go to records.jsonl; REPORT.md is regenerated from them.
"""

from __future__ import annotations

import argparse
import json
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
SCENARIOS = {
    "S1": "Lifetime without reads: write, one read after a delay; prefix sizes 5k, 55k and 220k tokens",
    "S2": "Does a read extend a 12h entry: write, read at 11 h, then at 13 h and 23 h",
    "S3": "Canary: a 5k prefix and the same 5k plus 50k, written separately. A: at T ask short then long at once, "
    "do they agree? B: does a short read at 11 h extend the long entry (long read at 13 h and 23 h)?",
    "S4": "As S3 A, when the long prefix was written in one piece and the short one never on its own",
    "S5": "prewarm: does it live as long as a normal write; what it costs and does on a live entry",
    "S6": "Tail: prefix plus overlay - is the prefix billed again as a write; is the tail cached",
    "S7": "Parallel cold start: 5 requests at once - how many writes are billed",
    "S8": "Controls: the 30m tier, and the bill above 272k input tokens",
}


# --- the plan ----------------------------------------------------------------------------------------------------


def plan() -> list[dict[str, Any]]:
    """Steps: {id, scenario, probe, at (seconds from start), action, prefix: [segment...], ttl, n}.

    A prefix is a list of segments; a segment is (salt, tokens). Requests whose segments share a start share a
    cached prefix; that is how S3 and S4 build the short/long pair.
    """
    steps: list[dict[str, Any]] = []

    def add(scenario: str, probe: str, at_h: float, action: str, prefix: list, ttl: str = "12h", n: int = 1):
        steps.append(
            {
                "id": f"{probe}@{at_h:g}h:{action}:{len([s for s in steps if s['probe'] == probe])}",
                "scenario": scenario,
                "probe": probe,
                "at": at_h * H,
                "action": action,
                "prefix": prefix,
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

    for t in (1, 6, 12.5, 18):
        p = f"S3A-{t:g}h"
        short, long = [[p, SHORT]], [[p, SHORT], [p + "+", LONG_EXTRA]]
        add("S3", p, 0, "write", short)
        add("S3", p, 0, "write", long)
        add("S3", p, t, "read", short)
        add("S3", p, t, "read", long)
    p = "S3B"
    add("S3", p, 0, "write", [[p, SHORT]])
    add("S3", p, 0, "write", [[p, SHORT], [p + "+", LONG_EXTRA]])
    add("S3", p, 11, "read", [[p, SHORT]])
    for at in (13, 23):
        add("S3", p, at, "read", [[p, SHORT], [p + "+", LONG_EXTRA]])

    for t in (1, 6, 12.5, 18):
        p = f"S4-{t:g}h"
        add("S4", p, 0, "write", [[p, SHORT], [p + "+", LONG_EXTRA]])
        add("S4", p, t, "read", [[p, SHORT]])
        add("S4", p, t, "read", [[p, SHORT], [p + "+", LONG_EXTRA]])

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


@dataclass
class Runner:
    run_dir: Path
    client: Any
    model: str
    max_usd: float
    clock: Callable[[], float]
    sleep: Callable[[float], None]
    api_key: str | None = None

    @property
    def state_path(self) -> Path:
        return self.run_dir / "schedule.json"

    def load_or_create(self, scenarios: set[str]) -> dict[str, Any]:
        if self.state_path.is_file():
            return json.loads(self.state_path.read_text())
        state = {
            "run_id": uuid.uuid4().hex[:12],
            "model": self.model,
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

    def estimate(self, step: dict[str, Any], prefix_tokens: int) -> float:
        """Worst case: the whole prefix is written, n times."""
        prices = provider.prices_for(self.model) or {"input": 0.0}
        return step["n"] * prefix_tokens * prices["input"] * provider.WRITE_MULTIPLIER[step["ttl"]] / 1e6

    def request(self, run_id: str, step: dict[str, Any], prefix: str) -> dict[str, Any]:
        tail = ["Overlay: one more paragraph that follows the cached prefix.\n" * 20, TAIL]
        req = provider.build_request(
            model=self.model,
            prefix=prefix,
            tail=tail if step["action"] == "tail" else [TAIL],
            ttl=step["ttl"],
            effort=provider.reasoning_effort(self.model, None),
            cache_key=f"cag-research-{run_id}-{step['probe']}",
            prewarm=step["action"] == "prewarm",
            structured=False,
        )
        req["max_output_tokens"] = 16
        return req

    def call(self, req: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        try:
            response = provider.create(self.client, req, self.api_key)
        except provider.ProviderError as e:
            return {"error": str(e), "seconds": round(time.monotonic() - started, 3)}
        u = provider.usage_of(response)
        return {
            "usage": {k: getattr(u, k) for k in ("input", "cached", "written", "written_30m", "written_12h", "output")},
            "uncached": u.uncached,
            "cost_usd": provider.cost_usd(u, provider.prices_for(self.model), req["prompt_cache_options"]["ttl"]),
            "output_text": (getattr(response, "output_text", "") or "")[:40],
            "seconds": round(time.monotonic() - started, 3),
        }

    def run(self, scenarios: set[str]) -> int:
        state = self.load_or_create(scenarios)
        state["stopped"] = None
        records = self.run_dir / "records.jsonl"
        for step in state["steps"]:
            if step["id"] in state["done"]:
                continue
            planned = state["start"] + step["at"]
            if planned > self.clock():
                self.sleep(planned - self.clock())
            prefix = prefix_text(state["run_id"], step["prefix"])
            est = self.estimate(step, len(prefix) // 4)
            if state["spent_usd"] + est > self.max_usd:
                state["stopped"] = (
                    f"--max-usd guard: spent ${state['spent_usd']:.4f}, next step {step['id']} could cost "
                    f"${est:.4f}, limit ${self.max_usd:.2f}"
                )
                self.save(state)
                print(state["stopped"], file=sys.stderr)
                return 2
            req = self.request(state["run_id"], step, prefix)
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
            with records.open("a") as f:
                for i, result in enumerate(results):
                    record = {
                        "step": step["id"],
                        "scenario": step["scenario"],
                        "probe": step["probe"],
                        "action": step["action"],
                        "ttl": step["ttl"],
                        "prefix_tokens": sum(tok for _, tok in step["prefix"]),
                        "prefix_tokens_est": len(prefix) // 4,
                        "planned_utc": _iso(planned),
                        "actual_utc": _iso(actual),
                        "hours_after_start": round((actual - state["start"]) / H, 4),
                        "replica": i,
                    } | result
                    f.write(json.dumps(record) + "\n")
                    state["spent_usd"] += result.get("cost_usd") or 0.0
            state["done"].append(step["id"])
            self.save(state)
        write_report(self.run_dir, state)
        return 0


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- the report --------------------------------------------------------------------------------------------------


def _hit(r: dict[str, Any]) -> str:
    if "error" in r:
        return "error"
    return "read" if r["usage"]["cached"] else ("write" if r["usage"]["written"] else "uncached")


def implications(scenario: str, rows: list[dict[str, Any]]) -> list[str]:
    """Plain statements derived from the records; no number in them is typed by hand."""
    ok = [r for r in rows if "error" not in r]
    reads = [r for r in ok if r["action"] == "read"]
    out = []
    if scenario == "S1" and reads:
        for size in sorted({r["prefix_tokens"] for r in reads}):
            sized = [r for r in reads if r["prefix_tokens"] == size]
            alive = [r["hours_after_start"] for r in sized if r["usage"]["cached"]]
            dead = [r["hours_after_start"] for r in sized if not r["usage"]["cached"]]
            hit = f"latest read that hit {max(alive):g} h after the write" if alive else "no read hit"
            miss = f"earliest read that missed {min(dead):g} h" if dead else "no read missed"
            out.append(f"~{size:,} tokens: {hit}; {miss}.")
        out.append("Warm-up is only worth considering if entries die before the documented minimum TTL.")
    elif scenario == "S7":
        writes = sum(1 for r in ok if r["action"] == "parallel" and r["usage"]["written"])
        parallel = sum(1 for r in ok if r["action"] == "parallel")
        out.append(f"{writes} of {parallel} parallel cold requests billed a write.")
        out.append("If more than one write is billed, the server-side cold-write lock is what prevents that cost.")
    else:
        for r in reads + [r for r in ok if r["action"] in ("tail", "prewarm")]:
            out.append(
                f"{r['probe']} {r['action']} at {r['hours_after_start']:g} h: {_hit(r)} "
                f"(cached {r['usage']['cached']:,}, written {r['usage']['written']:,})"
            )
    return out


def write_report(run_dir: Path, state: dict[str, Any], dry_run: bool | None = None) -> Path:
    path = run_dir / "records.jsonl"
    lines = path.read_text().splitlines() if path.is_file() else []
    records = [json.loads(line) for line in lines if line.strip()]
    dry = state.get("dry_run") if dry_run is None else dry_run
    title = "Cache research report" + (" (DRY RUN against the fake client: not provider data)" if dry else "")
    text = reporting.header(
        title,
        {
            "Run started (UTC)": _iso(state["start"]),
            "Model": state["model"],
            "Run id": state["run_id"],
            "Spent (estimate)": f"${state['spent_usd']:.4f}",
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
        text += "| probe | action | ttl | planned (UTC) | actual (UTC) | h | result | cached | written | cost $ |\n"
        text += "|---|---|---|---|---|---|---|---|---|---|\n"
        for r in rows:
            u = r.get("usage", {})
            cost = f"{r['cost_usd']:.5f}" if r.get("cost_usd") is not None else "n/a"
            text += (
                f"| {r['probe']} | {r['action']} | {r['ttl']} | {r['planned_utc']} | {r['actual_utc']} | "
                f"{r['hours_after_start']:g} | {_hit(r)} | {u.get('cached', '')} | {u.get('written', '')} | {cost} |\n"
            )
        text += "\nWhat it implies:\n\n" + "".join(f"- {line}\n" for line in implications(sid, rows)) + "\n"
    report = run_dir / "REPORT.md"
    report.write_text(text)
    return report


# --- smoke -------------------------------------------------------------------------------------------------------


def smoke(client: Any, model: str, api_key: str | None, run_id: str) -> dict[str, Any]:
    """One small write and read, one prewarm, and the lowest accepted reasoning effort."""
    runner = Runner(Path("."), client, model, 1.0, time.time, time.sleep, api_key)
    out: dict[str, Any] = {"model": model}
    prefix = prefix_text(run_id, [["smoke", 2_000]])
    write = runner.call(runner.request(run_id, {"action": "write", "ttl": "12h", "probe": "smoke"}, prefix))
    read = runner.call(runner.request(run_id, {"action": "read", "ttl": "12h", "probe": "smoke"}, prefix))
    pw_prefix = prefix_text(run_id, [["smoke-prewarm", 2_000]])
    pw = runner.call(runner.request(run_id, {"action": "prewarm", "ttl": "12h", "probe": "smoke-pw"}, pw_prefix))
    pw_read = runner.call(runner.request(run_id, {"action": "read", "ttl": "12h", "probe": "smoke-pw"}, pw_prefix))
    out["requests"] = {"write": write, "read": read, "prewarm": pw, "read_after_prewarm": pw_read}

    def u(r: dict[str, Any], key: str) -> int:
        return r.get("usage", {}).get(key, 0)

    out["checks"] = {
        "ttl 12h accepted and reported as ttl_12h_tokens": "error" not in write and u(write, "written_12h") > 0,
        "cached_tokens reports the read": u(read, "cached") > 0,
        "cache_write_tokens reports the write": u(write, "written") > 0,
        "prewarm accepted, writes without output": "error" not in pw and u(pw, "written") > 0 and u(pw, "output") == 0,
        "a read after prewarm hits": u(pw_read, "cached") > 0,
    }
    accepted = None
    for effort in ("none", "minimal", "low", "medium"):
        req = provider.build_request(model=model, prefix="Say OK.", tail=["OK?"], ttl="30m", effort=effort)
        req.pop("text")
        try:
            provider.create(client, req | {"max_output_tokens": 16}, api_key)
        except provider.ProviderError:
            continue
        accepted = effort
        break
    out["lowest_reasoning_effort_accepted"] = accepted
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
        client: Any = FakeClient(clock=vclock, delay=0.01)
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
    if args.smoke:
        result = smoke(client, args.model, api_key, uuid.uuid4().hex[:12])
        result["dry_run"] = args.dry_run
        result["when"] = reporting.utc_now()
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "smoke.json").write_text(json.dumps(result, indent=1))
        for check, passed in result["checks"].items():
            print(f"{'PASS' if passed else 'FAIL'}  {check}")
        print(f"lowest reasoning effort accepted: {result['lowest_reasoning_effort_accepted']}")
        print(f"details: {run_dir / 'smoke.json'}")
        return 0 if all(result["checks"].values()) else 1

    runner = Runner(run_dir, client, args.model, args.max_usd, clock, sleep, api_key)
    if args.dry_run and runner.state_path.is_file():  # resume the virtual clock where the last run stopped
        state = json.loads(runner.state_path.read_text())
        done_at = [s["at"] for s in state["steps"] if s["id"] in state["done"]]
        vclock.now = state["start"] + max(done_at, default=0.0)
    elif args.dry_run:
        state = runner.load_or_create(set(args.scenarios.split(",")))
        state["dry_run"] = True
        runner.save(state)
    code = runner.run(set(args.scenarios.split(",")))
    write_report(run_dir, json.loads(runner.state_path.read_text()))
    print(f"report: {run_dir / 'REPORT.md'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
