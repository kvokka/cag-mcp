"""The cache research harness in --dry-run: the whole schedule against the fake client."""

import importlib.util
import json
import sys
from pathlib import Path

import httpx2 as httpx
import openai
import pytest
from openai.types.responses import Response

from cag_mcp import provider
from cag_mcp.fake import FakeClient, tokens

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cache_ttl_run", ROOT / "research/cache_ttl/run.py")
research = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = research  # dataclasses resolves the module's annotations through sys.modules
spec.loader.exec_module(research)

START = 1_800_000_000.0


def runner(run_dir: Path, max_usd: float = 10.0, clock=None, **kw):
    clock = clock or research.VirtualClock(START)
    fake = FakeClient(clock=clock, answer=lambda request: {"answer": "OK"})
    return research.Runner(run_dir, fake, "gpt-6-luna", max_usd, clock, clock.sleep, dry_run=True, **kw), fake


def records(run_dir: Path) -> list[dict]:
    """Every record line of the journal, without the `pending` entries."""
    return [e for e in research.load_journal(run_dir) if not e.get("pending")]


def test_plan_covers_every_scenario_with_unique_salted_probes():
    steps = research.plan()
    assert {s["scenario"] for s in steps} == set(research.SCENARIOS)
    assert len({s["id"] for s in steps}) == len(steps)
    assert max(s["at"] for s in steps) == 24 * research.H  # about 26 hours with the slack of real requests
    s1 = {s["probe"] for s in steps if s["scenario"] == "S1"}
    assert len(s1) == 27  # 9 time points x 3 sizes, each on its own prefix
    a = research.prefix_text("run", [["S1-5k-1h", 5000]])
    b = research.prefix_text("run", [["S1-5k-3h", 5000]])
    assert a != b and a[40:] == b[40:]  # only the salt at the very start differs
    assert a.startswith("[cache research run run, salt S1-5k-1h]")


def test_dry_run_runs_the_whole_schedule_and_writes_the_report(tmp_path: Path):
    run_dir = tmp_path / "run"
    assert research.main(["--dry-run", "--run-dir", str(run_dir)]) == 0
    recs = records(run_dir)
    steps = research.plan()
    parallel_extra = sum(s["n"] - 1 for s in steps)
    assert len(recs) == len(steps) + parallel_extra
    assert all(r["planned_utc"] and r["actual_utc"] for r in recs)
    s1 = [r for r in recs if r["probe"] == "S1-5k-6h" and r["action"] == "read"][0]
    assert s1["hours_after_start"] == 6 and s1["usage"]["cached"] > 0
    report = (run_dir / "REPORT.md").read_text()
    assert "DRY RUN" in report and f"Steps done: {len(steps)} of {len(steps)}." in report
    for sid in research.SCENARIOS:
        assert f"## {sid}" in report
    assert "| openai |" in report and "| mcp |" in report and "| Python |" in report and "| uv |" in report
    assert "| Claude Code |" in report and "| cag-mcp commit |" in report and "| Model | gpt-6-luna |" in report


def test_max_usd_guard_stops_and_a_restart_resumes(tmp_path: Path):
    run_dir = tmp_path / "run"
    assert research.main(["--dry-run", "--run-dir", str(run_dir), "--max-usd", "0.2"]) == 2
    state = json.loads((run_dir / "schedule.json").read_text())
    assert state["stopped"].startswith("--max-usd guard") and state["spent_usd"] <= 0.2
    done_first = len(state["done"])
    assert 0 < done_first < len(state["steps"])
    assert "Stopped early" in (run_dir / "REPORT.md").read_text()

    assert research.main(["--dry-run", "--run-dir", str(run_dir)]) == 0
    state = json.loads((run_dir / "schedule.json").read_text())
    assert len(state["done"]) == len(state["steps"]) and state["stopped"] is None
    recs = [r for r in records(run_dir) if r["replica"] == 0]
    assert len(recs) == len({r["step"] for r in recs}) == len(state["steps"])  # nothing ran twice
    assert state["spent_usd"] == pytest.approx(sum(r["cost_usd"] for r in records(run_dir)))

    # A restart in a new process finds the simulated cache the stopped one left: the same reads hit and the
    # spend matches a run that never stopped.
    def outcomes(run_dir: Path) -> dict:
        return {r["step"]: (r["usage"]["cached"], r["usage"]["written"]) for r in records(run_dir)}

    whole, part = tmp_path / "whole", tmp_path / "part"
    assert research.main(["--dry-run", "--run-dir", str(whole), "--scenarios", "S2"]) == 0
    assert research.main(["--dry-run", "--run-dir", str(part), "--scenarios", "S2", "--max-usd", "0.065"]) == 2
    assert {r["action"] for r in records(part)} == {"write"}  # stopped after the original writes
    assert research.main(["--dry-run", "--smoke", "--run-dir", str(part)]) == 0  # its own entries, not the schedule's
    assert research.main(["--dry-run", "--run-dir", str(part), "--scenarios", "S2"]) == 0
    assert outcomes(part) == outcomes(whole)
    eleven = [v for k, v in outcomes(part).items() if "@11h:read" in k]
    assert len(eleven) == 2 and all(cached and not written for cached, written in eleven)
    spent = [json.loads((d / "schedule.json").read_text())["spent_usd"] for d in (whole, part)]
    assert spent[0] == pytest.approx(spent[1])


def test_smoke_dry_run(tmp_path: Path, capsys):
    assert research.main(["--dry-run", "--smoke", "--run-dir", str(tmp_path)]) == 0
    result = json.loads((tmp_path / "smoke.json").read_text())
    assert all(result["checks"].values()) and result["lowest_reasoning_effort_accepted"] == "none"
    assert "PASS" in capsys.readouterr().out


def test_a_crash_between_the_record_and_the_checkpoint_does_not_replay_a_billed_step(tmp_path: Path, monkeypatch):
    run_dir = tmp_path / "run"
    r, fake = runner(run_dir)
    real = research.Runner.checkpoint
    calls = {"n": 0}

    def crash_on_third(self, state, step):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt  # the record of the third step is on disk, the schedule does not say so
        real(self, state, step)

    monkeypatch.setattr(research.Runner, "checkpoint", crash_on_third)
    with pytest.raises(KeyboardInterrupt):
        r.run({"S7", "S2"})
    sent = len(fake.calls)
    state = json.loads((run_dir / "schedule.json").read_text())
    assert len(state["done"]) == 2 and len({rec["step"] for rec in records(run_dir)}) == 3

    monkeypatch.setattr(research.Runner, "checkpoint", real)
    r2, fake2 = runner(run_dir, clock=research.VirtualClock(START + 24 * research.H))
    assert r2.run({"S7", "S2"}) == 0
    state = json.loads((run_dir / "schedule.json").read_text())
    recs = records(run_dir)
    assert len(state["done"]) == len(state["steps"]) == len({rec["step"] for rec in recs})
    steps = {s["id"]: s for s in state["steps"]}
    assert sent + len(fake2.calls) == sum(s["n"] for s in steps.values())  # every request went out once
    assert len(recs) == sum(s["n"] for s in steps.values())
    assert state["spent_usd"] == pytest.approx(sum(rec["cost_usd"] for rec in recs))


def test_a_resume_must_use_the_same_model_and_mode(tmp_path: Path):
    run_dir = tmp_path / "run"
    assert research.main(["--dry-run", "--run-dir", str(run_dir), "--scenarios", "S7"]) == 0
    assert research.main(["--dry-run", "--run-dir", str(run_dir), "--model", "gpt-6.1-terra"]) == 1
    live, _ = runner(run_dir)
    live.dry_run = False
    with pytest.raises(ValueError, match="dry run"):
        live.load_or_create({"S7"})


def test_elapsed_time_is_measured_from_each_probes_actual_write(tmp_path: Path):
    """A write that runs late (a slow restart) and a read that runs late are both measured from what happened."""

    class LateClock(research.VirtualClock):
        def sleep(self, seconds: float) -> None:
            self.now += max(seconds, 0.0) + 0.25 * research.H  # every wait overshoots by 15 minutes

    clock = LateClock(START)
    r, _ = runner(tmp_path / "run", clock=clock)
    clock.now = START
    assert r.run({"S2"}) == 0
    recs = records(tmp_path / "run")
    write = next(rec for rec in recs if rec["action"] == "write")
    first_read = next(rec for rec in recs if rec["action"] == "read")
    assert write["actual_utc"] == write["planned_utc"]
    assert first_read["hours_after_write"] == pytest.approx(11.25)  # planned 11 h, ran 15 minutes late
    assert first_read["actual_utc"] != first_read["planned_utc"]

    late = LateClock(START)
    r, _ = runner(tmp_path / "late", clock=late)
    r.load_or_create({"S2"})
    late.now = START + 2 * research.H  # the process came up two hours after the planned start
    assert r.run({"S2"}) == 0
    recs = records(tmp_path / "late")
    write = next(rec for rec in recs if rec["action"] == "write")
    read = next(rec for rec in recs if rec["action"] == "read")
    assert write["hours_after_start"] == 2 and read["hours_after_write"] == pytest.approx(9.25)
    report = (tmp_path / "late" / "REPORT.md").read_text()
    assert "read at 9.25 h after the write" in report


def test_s3_and_s4_put_the_cache_boundaries_where_each_arm_needs_them(tmp_path: Path):
    steps = [s for s in research.plan() if s["scenario"] in ("S3", "S4")]
    s4_writes = [s for s in steps if s["scenario"] == "S4" and s["action"] == "write"]
    assert s4_writes and all(len(s["prefix"]) == 2 and s["breaks"] == [2] for s in s4_writes)  # one piece
    trials = {f"S4B{c}-{end}h" for c in ("", "-ctl") for end in (13, 23)}
    assert {s["probe"] for s in s4_writes} == {"S4A-1h", "S4A-6h", "S4A-12.5h", "S4A-18h"} | trials
    s3_long = [s for s in steps if s["scenario"] == "S3" and s["action"] == "write" and len(s["prefix"]) == 2]
    assert s3_long and all(s["breaks"] == [1, 2] for s in s3_long)

    def reads(probe: str) -> list:
        return [
            (s["at"] / research.H, len(s["prefix"])) for s in steps if s["probe"] == probe and s["action"] == "read"
        ]

    # each end point on its own salt: a trial with the short read, a control without it; no short write in S4
    assert reads("S4B-13h") == [(11, 1), (13, 2)] and reads("S4B-23h") == [(11, 1), (23, 2)]
    assert reads("S4B-ctl-13h") == [(13, 2)] and reads("S4B-ctl-23h") == [(23, 2)]

    r, fake = runner(tmp_path / "run")
    assert r.run({"S3", "S4"}) == 0
    by_step = {s["id"]: s for s in steps}
    for request, rec in zip(fake.calls, records(tmp_path / "run"), strict=True):
        step = by_step[rec["step"]]
        bounds = [text for text, _ in FakeClient.boundaries(request)]
        short = research.prefix_text(
            r_id := json.loads((tmp_path / "run/schedule.json").read_text())["run_id"], step["prefix"][:1]
        )
        full = research.prefix_text(r_id, step["prefix"])
        assert bounds == ([short, full] if step["breaks"] == [1, 2] else [full])
    recs = records(tmp_path / "run")
    s4b_short = next(rec for rec in recs if rec["probe"] == "S4B-13h" and rec["action"] == "read")
    assert s4b_short["hours_after_write"] == 11  # measured from the long write, the probe's only write
    report = (tmp_path / "run" / "REPORT.md").read_text()
    for arm in ("S3", "S4"):
        section = report.split(f"## {arm}")[1].split("## ")[0]
        assert (
            "(1 h after its write), long read at " in section
            # 12.5 h and 18 h: the short read misses and writes before the long read, which no longer counts
            and "2 of 4 scheduled pairs" in section
            and "B: short read at 11 h" in section
            and "B: long read at 13 h" in section
        )


def test_the_guard_counts_the_tail_the_output_cap_and_the_long_tier(tmp_path: Path):
    r, fake = runner(tmp_path / "run")
    step = {"action": "tail", "ttl": "12h", "probe": "p", "prefix": [["p", 5_000]], "breaks": [1]}
    req = r.request("run", step)
    assert req["max_output_tokens"] == research.MAX_OUTPUT_TOKENS
    prefix_only = provider.request_bytes(req) - sum(len(t.encode()) for t in (research.OVERLAY, research.TAIL))
    old_estimate = prefix_only / research.GUARD_BYTES_PER_TOKEN * 2.5 * 0.10 / 1e6
    assert r.estimate(req) > old_estimate
    assert r.estimate(req, 5) == pytest.approx(5 * r.estimate(req))
    # A cap that covers the prefix but not the tail and the output: the guard stops before the call.
    r.max_usd = (old_estimate + r.estimate(req)) / 2
    with pytest.raises(research.GuardStop):
        r.guard(req, 1, "step")
    assert fake.calls == []
    # Within the estimate, the recorded cost stays under it.
    r.max_usd = r.estimate(req)
    r.guard(req, 1, "step")
    assert r.call(req, r.estimate(req))["cost_usd"] <= r.max_usd
    # Above the long-prompt threshold the estimate uses the long tier.
    big = r.request("run", {"action": "read", "ttl": "12h", "probe": "q", "prefix": [["q", 300_000]]})
    tokens = -(-provider.request_bytes(big) // 3)
    standard = provider.cost_usd(
        provider.Usage(input=tokens, written=tokens, written_12h=tokens, output=research.MAX_OUTPUT_TOKENS),
        r.prices,
        "12h",
        long=False,
    )
    assert r.estimate(big) > 1.9 * standard


def test_a_full_dry_run_never_records_more_than_the_guard_estimated(tmp_path: Path):
    r, fake = runner(tmp_path / "run")
    assert r.run(set(research.SCENARIOS)) == 0
    by_step = {s["id"]: s for s in research.plan()}
    run_id = json.loads((tmp_path / "run/schedule.json").read_text())["run_id"]
    for rec in records(tmp_path / "run"):
        assert rec["cost_usd"] <= r.estimate(r.request(run_id, by_step[rec["step"]]))
    s8 = [rec for rec in records(tmp_path / "run") if rec["probe"] == "S8-long"]
    assert s8 and all(rec["tier"] == "long" for rec in s8)
    assert "estimated at the long-prompt tier" in (tmp_path / "run/REPORT.md").read_text()


def test_unknown_prices_are_rejected_and_smoke_is_guarded(tmp_path: Path, capsys):
    assert research.main(["--dry-run", "--run-dir", str(tmp_path / "x"), "--model", "mystery-model"]) == 1
    assert "no known prices" in capsys.readouterr().err
    assert research.main(["--dry-run", "--smoke", "--run-dir", str(tmp_path / "s"), "--max-usd", "0.0001"]) == 2
    result = json.loads((tmp_path / "s" / "smoke.json").read_text())
    assert result["stopped"].startswith("--max-usd guard") and result["spent_usd"] <= 0.0001


def test_a_torn_last_line_is_repaired_and_its_spend_counted_before_the_step_runs_again(tmp_path: Path):
    run_dir = tmp_path / "run"
    r, fake = runner(run_dir)
    assert r.run({"S2"}) == 0 and len(fake.calls) == 10
    path = run_dir / "records.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    lost = json.loads(lines[-1])
    path.write_text("".join(lines[:-1]) + lines[-1][: len(lines[-1]) // 2])  # the last record cut by a crash
    pending = next(e for e in research.load_journal(run_dir) if e.get("pending") and e["step"] == lost["step"])

    r2, fake2 = runner(run_dir, clock=research.VirtualClock(START + 24 * research.H))
    assert r2.run({"S2"}) == 0
    assert len(fake2.calls) == 1  # only the step whose record was lost
    assert path.read_text().endswith("\n") and (run_dir / "records.torn").is_file()
    recs = records(run_dir)  # every line parses: the new record did not join the fragment
    assert len(recs) == 10 and len(research.load_records(run_dir)) == 10
    state = json.loads((run_dir / "schedule.json").read_text())
    assert state["spent_usd"] == pytest.approx(sum(rec["cost_usd"] for rec in recs) + pending["estimate_usd"])

    r3, fake3 = runner(run_dir, clock=research.VirtualClock(START + 25 * research.H))
    assert r3.run({"S2"}) == 0 and fake3.calls == []


def test_a_partially_recorded_parallel_step_is_not_done(tmp_path: Path):
    run_dir = tmp_path / "run"
    r, _ = runner(run_dir)
    assert r.run({"S7"}) == 0
    path = run_dir / "records.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    first = [json.loads(line) for line in lines]
    assert first[0]["pending"] and first[0]["n"] == 5 and all(e["replicas"] == 5 for e in first[1:6])
    path.write_text("".join(lines[:4]) + lines[4][:20])  # pending + 3 of the 5 replicas, a 4th cut off

    r2, fake2 = runner(run_dir, clock=research.VirtualClock(START + 24 * research.H))
    assert r2.run({"S7"}) == 0
    assert len(fake2.calls) == 6  # the parallel step again (5) and the read after it
    kept = [rec for rec in research.load_records(run_dir) if rec["action"] == "parallel"]
    assert len(kept) == 5 and len({rec["attempt"] for rec in kept}) == 1 and kept[0]["attempt"] != first[1]["attempt"]
    all_recs = records(run_dir)
    state = json.loads((run_dir / "schedule.json").read_text())
    expected = sum(rec["cost_usd"] for rec in all_recs) + 2 * first[0]["estimate_usd"] / 5
    assert state["spent_usd"] == pytest.approx(expected)
    report = (run_dir / "REPORT.md").read_text()
    assert "5 successful parallel cold requests" in report and "sent again after an interrupted attempt" in report
    assert all(rec["retry"] for rec in kept) and not any(e.get("retry") for e in first[1:6])


@pytest.mark.parametrize("limit", ["nan", "inf", "-1"])
def test_an_invalid_spend_limit_is_refused(tmp_path: Path, capsys, limit: str):
    assert research.main(["--dry-run", "--run-dir", str(tmp_path / "x"), "--max-usd", limit]) == 1
    assert "--max-usd must be" in capsys.readouterr().err
    assert not (tmp_path / "x" / "records.jsonl").exists()


def rec(
    probe: str,
    action: str,
    hours: float,
    cached: int = 0,
    written: int = 0,
    tokens: int = 55_000,
    planned: float | None = None,
    **kw,
):
    scenario = probe.split("-")[0][:2]
    tier = kw.get("ttl", "12h")  # the write billed in the step's own tier, as the per-TTL split reports it
    usage = {"input": tokens, "cached": cached, "written": written, "output": 1}
    usage |= {"written_30m": written if tier == "30m" else 0, "written_12h": written if tier == "12h" else 0}
    return {
        "step": f"{probe}@{hours if planned is None else planned:g}h:{action}:0",
        "probe": probe,
        "scenario": scenario,
        "action": action,
        "hours_after_write": hours,
        "actual_ts": START + hours * research.H,
        "actual_utc": research._iso(START + hours * research.H),
        "prefix_tokens": tokens,
        "breakpoint_tokens": tokens,  # the provider's count up to the breakpoint: a whole read or write reaches it
        "prefix_key": probe,
        "ttl": "12h",
        "usage": usage,
        "cost_usd": 0.0,
    } | kw


def trial(probe: str, end: float, early: dict | None, term: dict | None, ctl: dict | None, ctl_age=None, **kw):
    """Reads of one extension end point: the trial's early and terminal reads and its control's terminal read; each
    dict holds the usage of a read (None: no record)."""
    out = []  # each arm's original write of the prefix its terminal read reads
    for p, d in ((f"{probe}-{end:g}h", term), (f"{probe}-ctl-{end:g}h", ctl)):
        key = (d or {}).get("prefix_key", p)
        if p.startswith("S3") and "+" in key:  # S3 B: the separate short write, then the long write that reads it
            out.append(rec(p, "write", 0, written=5_000, tokens=5_000, planned=0))
            out.append(rec(p, "write", 0, cached=5_000, written=50_000, planned=0, prefix_key=key))
        else:
            out.append(rec(p, "write", 0, written=55_000, planned=0, prefix_key=key))
    if early is not None:
        out.append(rec(f"{probe}-{end:g}h", "read", 11, planned=11, **early, **kw.get("early_kw", {})))
    if term is not None:
        out.append(rec(f"{probe}-{end:g}h", "read", end, planned=end, **term))
    if ctl is not None:
        out.append(rec(f"{probe}-ctl-{end:g}h", "read", ctl_age or end, planned=end, **ctl))
    return out


FULL, MISS = {"cached": 55_000}, {"written": 55_000}  # a whole-entry hit reads what its write left


def s2(*rows) -> str:
    return " ".join(research.implications("S2", [r for rows_ in rows for r in rows_]))


def test_extension_needs_a_control_that_missed_at_a_comparable_age():
    # The trial hit at 13 h after the 11 h read, its own control missed at 13 h: the read extended the entry.
    assert "The read at 11 h supports extension" in s2(
        trial("S2", 13, FULL, FULL, MISS), trial("S2", 23, FULL, MISS, MISS)
    )
    # Without the control, or with a control read 1 h later (an entry living 13.5 h explains both): inconclusive.
    for rows in (trial("S2", 13, FULL, FULL, None), trial("S2", 13, FULL, FULL, MISS, ctl_age=14)):
        text = s2(rows)
        assert "inconclusive" in text and "A read extends" not in text
    # A control that lived as long: does not show it.
    assert "does not show" in s2(trial("S2", 13, FULL, FULL, FULL))
    # The early read missed, or missed and wrote the entry again: cannot tell, nothing is claimed.
    for early in (MISS, {"cached": 0}):
        text = s2(trial("S2", 13, early, FULL, MISS))
        assert "cannot tell" in text and "extends_ttl = true" not in text
    # Gone 2 h after the read: no extension. Gone 12 h after it: consistent either way.
    assert "keep `cache_read_extends_ttl = false`" in s2(trial("S2", 13, FULL, MISS, MISS))
    text = s2(trial("S2", 23, FULL, MISS, MISS))
    assert "consistent with and without extension" in text and "inconclusive" in text


def test_a_control_miss_counts_only_at_or_before_the_trials_hit_and_after_recorded_writes():
    # One natural lifetime of 13.1 h explains a trial hit at 13.0 h and a control miss at 13.2 h.
    text = s2(trial("S2", 13, FULL, FULL, MISS, ctl_age=13.2))
    assert "counts only at the trial's age" in text and "A read extends" not in text
    # A control that missed at 12.9 h, before the trial's hit at 13 h, supports it.
    assert "The read at 11 h supports extension" in s2(trial("S2", 13, FULL, FULL, MISS, ctl_age=12.9))
    # Without a recorded billed write in either arm, or after a replayed request, no causal verdict.
    rows = trial("S2", 13, FULL, FULL, MISS)
    for drop in ("S2-13h", "S2-ctl-13h"):
        text = s2([r for r in rows if not (r["probe"] == drop and r["action"] == "write")])
        assert "no write of the tested prefix billed in the 12h tier" in text and "A read extends" not in text
    for i in range(len(rows)):
        text = s2([r | {"retry": True} if j == i else r for j, r in enumerate(rows)])
        assert "sent again after an interrupted attempt" in text and "A read extends" not in text


def canary(t: float, short: dict, long: dict, sid: str = "S3") -> list[dict]:
    """One A pair of S3: both original writes, then the short and the long read at `t`."""
    p = f"{sid}A-{t:g}h"
    key = f"{p}+{p}+"
    return [
        rec(p, "write", 0, written=5_000, tokens=5_000, planned=0),
        rec(p, "write", 0, cached=5_000, written=50_000, prefix_key=key, planned=0),
        rec(p, "read", t, tokens=5_000, planned=t, **short),
        rec(p, "read", t, prefix_key=key, planned=t, **long),
    ]


def pair_line(lines: list[str], t: float) -> str:
    return next(line for line in lines if line.startswith(f"A, planned {t:g} h"))


def test_the_canary_agrees_only_with_a_hit_on_the_whole_long_entry():
    rows = canary(6, {"cached": 5_000}, {"cached": 5_000, "written": 50_000})
    lines = research.implications("S3", rows)
    assert pair_line(lines, 6).endswith(
        "short [read, cached 5,000 of 5,000], long [read, write, cached 5,000 of 55,000]: disagree."
    )
    assert any("the canary disagreed" in line for line in lines)
    rows[-1]["usage"] |= {"cached": 55_000, "written": 0}
    assert pair_line(research.implications("S3", rows), 6).endswith(": agree (both live).")


def test_an_incomplete_canary_comparison_is_no_stand_in():
    hit, long_hit = {"cached": 5_000}, {"cached": 55_000}
    failed = [
        rec(f"S3A-{t:g}h", "read", t, planned=t, error="timeout", prefix_key=key)
        for t in (6, 12.5, 18)
        for key in (f"S3A-{t:g}h", f"S3A-{t:g}h+S3A-{t:g}h+")
    ]
    lines = research.implications("S3", canary(1, hit, long_hit) + failed)
    assert pair_line(lines, 1).endswith(
        "short [read, cached 5,000 of 5,000], long [read, cached 55,000 of 55,000]: agree (both live)."
    )
    assert pair_line(lines, 6) == "A, planned 6 h: no pair (a read failed or did not run)."
    assert any("1 of 4 scheduled pairs are complete and valid" in x and "insufficient data" in x for x in lines)
    assert not any("stand in for" in line for line in lines)
    # agreement on both states: live long entries at 1 h and 6 h, both entries gone at 12.5 h and 18 h, where the
    # short read wrote nothing (so it cannot have displaced the long entry before the long read)
    complete = [r for t in research.CANARY_TS for r in canary(t, *((hit, long_hit) if t < 12 else ({}, MISS)))]
    lines = research.implications("S3", complete)
    assert pair_line(lines, 18).endswith(": agree (both gone).")
    assert any("4 of 4 scheduled pairs" in x and "could stand in for checking a large entry" in x for x in lines)
    # A replayed probe, or one without its original write, keeps its tokens in the report but is not counted.
    for broken, why in (
        ([r | {"retry": True} if r["probe"] == "S3A-18h" else r for r in complete], "interrupted attempt"),
        (
            [r for r in complete if not (r["probe"] == "S3A-18h" and r["action"] == "write")],
            "no original write billed in its TTL tier",
        ),
    ):
        lines = research.implications("S3", broken)
        assert ": agree (both gone) (not counted: " in pair_line(lines, 18) and why in pair_line(lines, 18)
        assert any("3 of 4 scheduled pairs" in x and "insufficient data" in x for x in lines)
        assert not any("stand in for" in line for line in lines)


def test_a_canary_pair_whose_long_read_went_out_hours_later_is_not_counted(tmp_path: Path, monkeypatch):
    r, _ = runner(tmp_path / "run")
    request = research.Runner.request

    def late_long(self, run_id, step):  # the long read planned at 1 h waits until 5 h
        if step["probe"] == "S3A-1h" and step["action"] == "read" and len(step["prefix"]) == 2:
            r.clock.now = START + 5 * research.H
        return request(self, run_id, step)

    monkeypatch.setattr(research.Runner, "request", late_long)
    assert r.run({"S3"}) == 0
    s3 = section((tmp_path / "run" / "REPORT.md").read_text(), "S3")
    line = next(x for x in s3.splitlines() if x.startswith("- A, planned 1 h"))
    assert "(1 h after its write), long read at " in line and "(5 h)" in line
    assert line.endswith(": agree (both live) (not counted: the reads ran up to 14400 s apart, more than 300 s).")
    assert "1 of 4 scheduled pairs are complete and valid" in s3 and "stand in for" not in s3


def test_a_long_read_that_hit_only_its_short_start_is_no_long_prefix_hit():
    # S3 B: the long entry is gone but the long read still hits the 5k before its first breakpoint.
    # It took exactly what an observed request of its 5k start left: its own entry was not read.
    long = {"prefix_key": "S3B-13h+S3B-13h+"}
    rows = trial("S3B", 13, {"cached": 5_000, "tokens": 5_000}, {"cached": 5_000} | long, MISS | long)
    lines = research.implications("S3", rows)
    assert any("B: long read at 13 h after the write (S3B-13h): read." in line for line in lines)
    assert any("the entry was gone" in line for line in lines) and not any("A read extends" in x for x in lines)
    rows = trial("S3B", 13, {"cached": 5_000, "tokens": 5_000}, FULL | long, {"cached": 5_000} | long)
    short_write = rec("S3B-ctl-13h", "write", 0, written=5_000, tokens=5_000, planned=0, prefix_key="S3B-13h")
    assert any(
        line.startswith("B: The short read at 11 h supports extension")
        for line in research.implications("S3", [short_write] + rows)
    )


def test_an_s3_terminal_miss_a_full_ttl_after_the_short_read_does_not_contradict_extension(tmp_path: Path, monkeypatch):
    # The long entry is written a second after the short one, and a read keeps every entry of its probe exactly 12 h
    # from the read: the 23 h terminal read misses exactly 12 h after the short read, which fits both outcomes.
    r = natural_lifetime_runner(tmp_path / "run", monkeypatch, 12, read_extends=False)
    request, create = research.Runner.request, r.client._create

    def late_long_write(self, run_id, step):
        if step["probe"].startswith("S3B") and step["action"] == "write" and len(step["prefix"]) == 2:
            r.clock.now += 1
        return request(self, run_id, step)

    def read_keeps_the_probe(**req):
        out = create(**req)
        if out.usage.input_tokens_details.cached_tokens:
            scope = (req["model"], req["prompt_cache_key"])
            for key, (exp, ttl) in r.client.cache.items():
                if key[:2] == scope:
                    r.client.cache[key] = (max(exp, r.clock() + 12 * research.H), ttl)
        return out

    monkeypatch.setattr(research.Runner, "request", late_long_write)
    r.client.responses.create = read_keeps_the_probe
    assert r.run({"S3"}) == 0
    s3 = section((tmp_path / "run" / "REPORT.md").read_text(), "S3")
    assert "B: end point 13 h: " in s3 and "only the entry that was read lived" in s3
    assert "a full minimum TTL after the read: consistent with and without extension" in s3
    assert "was gone less than the minimum TTL" not in s3
    assert "B: The short read at 11 h supports extension" in s3


def natural_lifetime_runner(run_dir: Path, monkeypatch, lifetime_h: float, read_extends: bool):
    """The fake with 12h entries that naturally live `lifetime_h`; with `read_extends` a read refreshes only the
    entry it hit (the longest boundary it read), so a short read never refreshes the long entry."""
    from cag_mcp import fake as fake_module

    # the fake's own table only: the harness keeps judging against the documented 12 h minimum
    monkeypatch.setattr(fake_module, "TTL_SECONDS", fake_module.TTL_SECONDS | {"12h": lifetime_h * research.H})
    clock = research.VirtualClock(START)
    fake = FakeClient(clock=clock, answer=lambda request: {"answer": "OK"}, read_extends_12h=read_extends)
    return research.Runner(run_dir, fake, "gpt-6-luna", 10.0, clock, clock.sleep, dry_run=True)


def section(report: str, sid: str) -> str:
    return report.split(f"## {sid}\n")[1].split("\n## ")[0]


def test_a_15h_natural_lifetime_refreshed_only_by_long_reads_is_not_attributed_to_the_short_read(
    tmp_path: Path, monkeypatch
):
    r = natural_lifetime_runner(tmp_path / "run", monkeypatch, 15, read_extends=True)
    assert r.run({"S3", "S4"}) == 0
    report = (tmp_path / "run" / "REPORT.md").read_text()
    s3 = section(report, "S3")
    assert "B: short read at 11 h after the write (S3B-13h): read." in s3
    assert "B: long read at 13 h after the write (S3B-13h): read." in s3  # alive by its natural lifetime
    assert "B: long read at 13 h after the write (S3B-ctl-13h): read." in s3  # and so is its control
    assert "B: A control without the short read at 11 h lived as long" in s3
    for sid in ("S3", "S4"):
        assert "A read extends" not in section(report, sid)


UNDECIDED = "no ground to change `cache_read_extends_ttl` from its default `false`"


def test_an_independent_comparison_shows_a_read_that_extends_the_entry(tmp_path: Path, monkeypatch):
    # Entries live 12.1 h and a read restarts the full lifetime: the trial is still whole 12 h after the read, which
    # the report gives as the observed survival interval without deciding the full-reset setting.
    r = natural_lifetime_runner(tmp_path / "reset", monkeypatch, 12.1, read_extends=True)
    assert r.run({"S2"}) == 0
    text = section((tmp_path / "reset" / "REPORT.md").read_text(), "S2")
    assert "the control without the read at 11 h was [no read, write] at 13 h" in text
    assert "it was whole 23 h after its write and 12 h after the read, its control gone 23 h after its write" in text
    assert "The read at 11 h supports extension" in text and UNDECIDED in text
    assert "A read extends the entry" not in text and "= true` predicts" not in text
    # A full refresh to exactly 12 h: the 23 h read finds the entry just gone, so only the 13 h contrast counts.
    r = natural_lifetime_runner(tmp_path / "ext", monkeypatch, 12, read_extends=True)
    assert r.run({"S2"}) == 0
    text = section((tmp_path / "ext" / "REPORT.md").read_text(), "S2")
    assert "whole 13 h after its write and 2 h after the read, its control gone 13 h after its write" in text
    assert "The read at 11 h supports extension" in text and UNDECIDED in text
    assert "= true` predicts" not in text and "A read extends the entry" not in text
    # The same schedule against entries that a read does not refresh.
    r = natural_lifetime_runner(tmp_path / "plain", monkeypatch, 12, read_extends=False)
    assert r.run({"S2"}) == 0
    text = section((tmp_path / "plain" / "REPORT.md").read_text(), "S2")
    assert "did not restart a full TTL" in text and "supports extension" not in text


def shaped_runner(run_dir: Path, lifetime_h, refresh_h: float | None):
    """The fake with entries that live `lifetime_h(probe)` hours from their write and that a read keeps alive until
    `refresh_h` hours after it (never shortened; None: a read refreshes nothing)."""
    clock = research.VirtualClock(START)
    fake = FakeClient(clock=clock, answer=lambda request: {"answer": "OK"}, read_extends_12h=True)
    create = fake._create

    def shaped(**req):
        now, before = clock(), dict(fake.cache)
        out = create(**req)
        probe = req["prompt_cache_key"]
        for key, (exp, ttl) in fake.cache.items():
            old = before.get(key)
            if key[1] != probe or old == (exp, ttl):  # another probe's entry, or untouched
                continue
            if old is None or old[0] <= now:  # written by this request
                fake.cache[key] = (now + lifetime_h(probe) * research.H, ttl)
            elif exp != old[0]:  # a live entry this request read
                keep = old[0] if refresh_h is None else max(old[0], now + refresh_h * research.H)
                fake.cache[key] = (keep, ttl)
        return out

    fake.responses.create = shaped
    return research.Runner(run_dir, fake, "gpt-6-luna", 10.0, clock, clock.sleep, dry_run=True)


def test_an_early_read_that_ran_past_the_minimum_shows_no_extension(tmp_path: Path):
    # The read planned at 11 h went out at 13 h: the entry was alive unread at the age its control was gone, so its
    # later hit does not follow from the read. Hand-built rows for S2 and S3 B, then the runner paused 10.5 to 13 h
    # against entries a read does not refresh (the S2-13h entry happens to live 13.5 h, the others 12.5 h).
    late = START + 13 * research.H
    delayed = {"actual_ts": late, "actual_utc": research._iso(late), "hours_after_write": 13}
    long = {"prefix_key": "S3B-13h+S3B-13h+"}
    s3 = trial("S3B", 13, {"cached": 5_000, "tokens": 5_000}, FULL | long, MISS | long, early_kw=delayed)
    for sid, rows in (("S2", trial("S2", 13, FULL, FULL, MISS, early_kw=delayed)), ("S3", s3)):
        t = START + 13.05 * research.H  # the terminal read just after the delayed one
        rows[-2] |= {"actual_ts": t, "actual_utc": research._iso(t), "hours_after_write": 13.05}
        text = " ".join(research.implications(sid, rows))
        assert "up to 13 h after the tested entry's observed write, past the documented minimum" in text
        assert "may have outlived its control before it was read: cannot tell" in text
        assert "supports extension" not in text and "Extension is inconclusive" in text
    r = shaped_runner(tmp_path / "run", lambda probe: 13.5 if probe.endswith("-S2-13h") else 12.5, None)
    clock = r.clock

    def paused(seconds: float) -> None:  # the machine slept from 10.5 h to 13 h
        clock.now += max(seconds, 0.0)
        if START + 10.5 * research.H < clock.now < START + 13 * research.H:
            clock.now = START + 13 * research.H

    r.sleep = paused
    assert r.run({"S2"}) == 0
    text = section((tmp_path / "run" / "REPORT.md").read_text(), "S2")
    assert "may have outlived its control before it was read" in text and "supports extension" not in text
    # the timely control: the same outcomes after a read at 11 h support extension
    assert "The read at 11 h supports extension" in s2(trial("S2", 13, FULL, FULL, MISS))


def test_extension_claims_stay_within_what_the_end_points_measured(tmp_path: Path):
    # Variable retention, no refresh: the trials' entries happen to live 14 h, the controls' 12 h.
    r = shaped_runner(tmp_path / "var", lambda key: 12 if "-ctl-" in key else 14, None)
    assert r.run({"S2", "S3"}) == 0
    report = (tmp_path / "var" / "REPORT.md").read_text()
    for sid, what in (("S2", "The read at 11 h"), ("S3", "B: The short read at 11 h")):
        text = section(report, sid)
        assert f"{what} supports extension" in text and UNDECIDED in text
        assert "cannot exclude entries that simply live different lengths" in text
        assert "= true` predicts" not in text and "keep the cache alive" not in text
    # Uniform 12 h entries that a read keeps only 3 h: the 13 h contrast bounds the extension, the 23 h trial misses.
    r = shaped_runner(tmp_path / "short", lambda key: 12, 3)
    assert r.run({"S2"}) == 0
    text = section((tmp_path / "short" / "REPORT.md").read_text(), "S2")
    assert "whole 13 h after its write and 2 h after the read" in text and "bounds how long the entry" in text
    assert "The read at 11 h supports extension" in text and "= true` predicts" not in text
    # A read keeps the entry only 1.5 h: it lives until 12.5 h, past the minimum, and is gone by the 13 h read.
    r = shaped_runner(tmp_path / "shorter", lambda key: 12, 1.5)
    assert r.run({"S2"}) == 0
    text = section((tmp_path / "shorter" / "REPORT.md").read_text(), "S2")
    assert (
        "the entry was gone 2 h after the read, less than the minimum TTL: the read did not restart a full TTL" in text
    )
    assert "The read at 11 h did not restart a full TTL" in text and "past the minimum TTL:" not in text
    assert "supports extension" not in text


def test_no_end_point_promotes_a_late_hit_to_a_full_reset(tmp_path: Path, monkeypatch):
    # Trials' entries live 24 h by themselves, controls' 12 h, and a read refreshes nothing: the 23 h hit is as far
    # past the read as a full reset would leave it, but it decides nothing about the reset.
    r = shaped_runner(tmp_path / "long", lambda key: 12 if "-ctl-" in key else 24, None)
    assert r.run({"S2"}) == 0
    text = section((tmp_path / "long" / "REPORT.md").read_text(), "S2")
    assert "end point 23 h:" in text and "12 h after the read, its control gone 23 h after its write" in text
    assert "The read at 11 h supports extension" in text and UNDECIDED in text
    assert "A read extends the entry" not in text and "= true" not in text
    # Uniform 12 h entries that a read keeps 11.9 h, and the trial's early read goes out 7.5 minutes late: the 23 h
    # hit is only 11.875 h after the read.
    r = shaped_runner(tmp_path / "late", lambda key: 12, 11.9)
    request = research.Runner.request

    def late_early(self, run_id, step):
        if step["probe"] == "S2-23h" and step["action"] == "read" and step["at"] == research.EARLY_READ_H * research.H:
            r.clock.now += 7.5 * 60
        return request(self, run_id, step)

    monkeypatch.setattr(research.Runner, "request", late_early)
    assert r.run({"S2"}) == 0
    text = section((tmp_path / "late" / "REPORT.md").read_text(), "S2")
    assert "11.88 h after the read" in text and "The read at 11 h supports extension" in text and UNDECIDED in text
    assert "A read extends the entry" not in text and "= true" not in text


def test_a_13_1h_lifetime_with_a_control_read_later_than_the_trial_is_no_extension(tmp_path: Path, monkeypatch):
    r = natural_lifetime_runner(tmp_path / "run", monkeypatch, 13.1, read_extends=False)
    request = research.Runner.request

    def late_control(self, run_id, step):  # the control's terminal read goes out 0.2 h late
        if step["probe"] == "S2-ctl-13h" and step["action"] == "read":
            r.clock.now += 0.2 * research.H
        return request(self, run_id, step)

    monkeypatch.setattr(research.Runner, "request", late_control)
    assert r.run({"S2"}) == 0
    text = section((tmp_path / "run" / "REPORT.md").read_text(), "S2")
    assert "terminal read at 13 h was [read]" in text and "control without the read at 11 h was [no read" in text
    assert "at 13.2 h" in text and "A read extends" not in text and "extends_ttl = true" not in text


def test_a_control_that_missed_a_fraction_of_a_second_after_the_trials_hit_is_no_extension(tmp_path: Path, monkeypatch):
    # Entries live 13 h and 0.08 s; the control's terminal read goes out 0.1 s after the trial's: both ages round to
    # 13.0 h, but the control is the older one, so one natural lifetime explains both.
    r = natural_lifetime_runner(tmp_path / "run", monkeypatch, 13 + 0.08 / research.H, read_extends=False)
    request = research.Runner.request

    def late_control(self, run_id, step):
        if step["probe"] == "S2-ctl-13h" and step["action"] == "read":
            r.clock.now += 0.1
        return request(self, run_id, step)

    monkeypatch.setattr(research.Runner, "request", late_control)
    assert r.run({"S2"}) == 0
    text = section((tmp_path / "run" / "REPORT.md").read_text(), "S2")
    assert "terminal read at 13 h was [read]" in text and "control without the read at 11 h was [no read" in text
    assert "counts only at the trial's age" in text and "A read extends" not in text


def test_a_read_after_a_write_without_usage_has_no_age_and_no_lifetime_claim(tmp_path: Path, monkeypatch):
    run_dir = tmp_path / "run"
    r, _ = runner(run_dir)
    call = research.Runner.call

    def lost_write(self, req, estimate, **kw):  # the 5k write at 0.5 h answers without usage; the fake never caches it
        if req["prompt_cache_key"].endswith("-S1-5k-0.5h") and self.clock() == START:
            with self._lock:
                self.spent += estimate
            return {"error": "the response carries no usage", "cost_usd": estimate, "cost_estimated": True}
        return call(self, req, estimate, **kw)

    monkeypatch.setattr(research.Runner, "call", lost_write)
    assert r.run({"S1"}) == 0
    read = next(x for x in records(run_dir) if x["probe"] == "S1-5k-0.5h" and x["action"] == "read")
    assert read["usage"]["written"] and not read["usage"]["cached"]  # a cold miss that wrote the entry
    assert read["hours_after_write"] is None and read["write_ts"] is None
    s1 = section((run_dir / "REPORT.md").read_text(), "S1")
    assert "| S1-5k-0.5h | read | 12h |" in s1 and "| n/a | no read, write |" in s1  # the row stays
    assert "(estimate: billing unknown)" in s1  # and so does the lost write's charge
    assert "1 reads (S1-5k-0.5h) are left out of the lifetime" in s1
    five_k = s1.split("~5,000 tokens: reads that hit")[1].split("~55,000 tokens")[0]
    assert "die early" not in five_k and "No read missed before the documented 12h minimum" in five_k


class Crash(Exception):
    pass


def test_a_replayed_terminal_read_that_hits_the_lost_attempts_write_is_no_extension(tmp_path: Path, monkeypatch):
    run_dir = tmp_path / "run"
    r = natural_lifetime_runner(run_dir, monkeypatch, 12, read_extends=False)
    call = research.Runner.call

    def crash_after_terminal(self, req, estimate, **kw):  # the 13 h read misses and writes, then the process dies
        out = call(self, req, estimate, **kw)
        if req["prompt_cache_key"].endswith("-S2-13h") and self.clock() - START >= 13 * research.H:
            raise Crash
        return out

    monkeypatch.setattr(research.Runner, "call", crash_after_terminal)
    with pytest.raises(Crash):
        r.run({"S2"})
    monkeypatch.setattr(research.Runner, "call", call)
    resumed = research.Runner(run_dir, r.client, "gpt-6-luna", 10.0, r.clock, r.clock.sleep, dry_run=True)
    assert resumed.run({"S2"}) == 0
    lost = [e for e in research.load_journal(run_dir) if e.get("pending") and e["step"] == "S2-13h@13h:read:2"]
    assert len(lost) == 2  # the lost attempt and its replay; the lost one is still charged at its estimate
    assert resumed.spent == pytest.approx(sum(x["cost_usd"] for x in records(run_dir)) + lost[0]["estimate_usd"])
    text = section((run_dir / "REPORT.md").read_text(), "S2")
    replay = [x for x in records(run_dir) if x["probe"] == "S2-13h" and x.get("retry")]
    assert replay and replay[0]["usage"]["cached"] and replay[0]["hours_after_write"] == 13  # hit the lost write
    assert "S2-13h" in text  # the row is kept in the table
    assert "sent again after an interrupted attempt" in text and "A read extends" not in text
    # its listed age counts from the observed write and says so
    assert "read at 13 h from the last observed write (a lost attempt may have written later)" in text


def test_s6_without_cache_activity_reports_no_write():
    s6 = [rec("S6", "write", 0, written=55_000), rec("S6", "tail", 0.5, uncached=55_000)]
    line = next(line for line in research.implications("S6", s6) if line.startswith("tail"))
    assert "nothing was read from or written to the cache" in line and "billed again" not in line


def test_s7_reports_observed_counts_and_overlap_without_inferring_provider_internals():
    def copies(written, *spans):
        return [
            rec("S7", "parallel", 0, written=int(i in written), cached=0, replica=i) | span
            for i, span in enumerate(spans)
        ]

    # five overlapping copies: one billed write, four misses that wrote nothing
    raced = copies({0}, *({"sent_ts": START + i, "done_ts": START + 10 + i} for i in range(5)))
    lines = research.implications("S7", raced)
    assert (
        "1 of 5 successful parallel cold requests billed a write; 0 read from the cache; 0 of 5 copies failed." in lines
    )
    assert any(x.startswith("5 of 5 copies overlapped every other copy") for x in lines)
    # staggered copies, several billed writes
    late = copies({0, 1, 2}, *({"sent_ts": START + 20 * i, "done_ts": START + 20 * i + 10} for i in range(5)))
    lines = research.implications("S7", late)
    assert lines[0].startswith("3 of 5 successful") and any(x.startswith("0 of 5 copies overlapped") for x in lines)
    lines = research.implications("S7", copies({0}, *({} for _ in range(5))))
    assert any("Whether the copies overlapped in time is unknown" in x for x in lines)
    for rows in (raced, late):
        text = " ".join(research.implications("S7", rows))
        assert "serialized" not in text and "lock" not in text


def test_s7_records_each_copys_dispatch_time_and_shows_its_span(tmp_path: Path, monkeypatch):
    run_dir = tmp_path / "run"
    r, _ = runner(run_dir)
    clock = r.clock
    real = research.Runner.call

    def staggered(self, req, estimate, **kw):  # every copy takes 2 s of the virtual clock
        out = real(self, req, estimate, **kw)
        clock.now += 2
        return out

    monkeypatch.setattr(research.Runner, "call", staggered)
    assert r.run({"S7"}) == 0
    copies = [x for x in records(run_dir) if x["action"] == "parallel"]
    assert all(x["actual_ts"] == x["sent_ts"] and x["actual_utc"] == research._iso(x["sent_ts"]) for x in copies)
    assert all(x["hours_after_write"] == 0 for x in copies)
    s7 = section((run_dir / "REPORT.md").read_text(), "S7")
    parallel = [x for x in s7.splitlines() if "| parallel |" in x]
    assert len(parallel) == 5 and all("(sent " in x and "returned " in x for x in parallel)


def test_s6_without_an_observed_write_makes_no_billing_claim():
    s6 = [rec("S6", "write", 0, error="no usage"), rec("S6", "tail", 0.5, written=55_000, hours_after_write=None)]
    s6[1]["uncached"] = 55_000
    line = next(line for line in research.implications("S6", s6) if line.startswith("tail"))
    assert (
        "the write that dates the entry it met (the latest of the prefix) was not observed" in line
        and "billed again as a write" not in line
    )


def test_no_warm_up_claim_without_a_read_inside_the_minimum():
    late = [
        rec("S1-5k-14h", "write", 0, written=5_000, tokens=5_000),
        rec("S1-5k-14h", "read", 14, 5_000, tokens=5_000),
    ]
    lines = research.implications("S1", late)
    assert any("No counted read ran within the documented 12h minimum" in x for x in lines)
    assert not any("No read missed" in x or "die early" in x for x in lines)
    inside = [rec("S1-5k-6h", "write", 0, written=5_000, tokens=5_000), rec("S1-5k-6h", "read", 6, 5_000, tokens=5_000)]
    lines = research.implications("S1", late + inside)
    assert any("No read missed before the documented 12h minimum (reads within it hit up to 6 h)" in x for x in lines)


def test_no_canary_pair_is_not_reported_as_agreement():
    lines = research.implications("S3", [rec("S3A-1h", "write", 0, written=5_000, tokens=5_000)])
    assert any("0 of 4 scheduled pairs are complete and valid: insufficient data" in x for x in lines)
    assert not any("agreed" in x for x in lines)


def prewarm_pair(d: float, s1_age: float, s5_age: float, s1: dict, s5: dict) -> list[dict]:
    """The S1 55k probe and the S5 prewarm probe of planned delay `d`: each original write, then its read."""
    p1, p5 = f"S1-55k-{d:g}h", f"S5-prewarm-{d:g}h"
    return [
        rec(p1, "write", 0, written=55_000, planned=0),
        rec(p5, "prewarm", 0, written=55_000, planned=0),
        rec(p1, "read", s1_age, planned=d, **s1),
        rec(p5, "read", s5_age, planned=d, **s5),
    ]


def test_s5_pairs_by_planned_delay_despite_live_jitter():
    hit = {"cached": 55_000}
    rows = prewarm_pair(1, 0.98, 1.02, hit, hit) + prewarm_pair(12.5, 12.53, 12.55, MISS, hit)
    lines = research.implications("S5", [r for r in rows if r["scenario"] == "S5"], rows)
    assert (
        "planned 1h: prewarmed entry read at 1.02 h [read], normal write (S1, 55k) read at 0.98 h [read]: agree."
        in lines
    )
    assert any("their lifetimes differ" in x for x in lines if x.startswith("planned 12.5h"))  # the older one lived
    assert any("did not match normal writes: their lifetimes differ at 1 of 4" in line for line in lines)
    assert any("insufficient data" in line for line in research.implications("S5", rows[1::2]))
    every = [r for d in research.PREWARM_DELAYS for r in prewarm_pair(d, d, d, hit, hit)]
    assert "Prewarmed entries matched normal writes at all 4 planned delays." in research.implications("S5", every)
    # A pair without its original write, or with a replayed request, keeps its line but is not counted.
    for broken in (
        [r for r in every if not (r["probe"] == "S5-prewarm-14h" and r["action"] == "prewarm")],
        [r | {"retry": True} if r["probe"] == "S1-55k-14h" else r for r in every],
    ):
        lines = research.implications("S5", broken)
        assert any(x.startswith("planned 14h") and "(not counted: " in x for x in lines)
        assert any("3 of 4 planned delays agree" in x and "insufficient data" in x for x in lines)


def test_a_late_prewarm_read_explained_by_one_shared_lifetime_is_inconclusive(tmp_path: Path, monkeypatch):
    # Prewarmed and ordinary entries both live 13.1 h; the prewarm read planned at 12.5 h goes out an hour late.
    r = natural_lifetime_runner(tmp_path / "run", monkeypatch, 13.1, read_extends=False)
    request = research.Runner.request

    def late(self, run_id, step):
        if step["probe"] == "S5-prewarm-12.5h" and step["action"] == "read":
            r.clock.now += research.H
        return request(self, run_id, step)

    monkeypatch.setattr(research.Runner, "request", late)
    assert r.run({"S1", "S5"}) == 0
    s5 = section((tmp_path / "run" / "REPORT.md").read_text(), "S5")
    assert (
        "planned 12.5h: prewarmed entry read at 13.5 h [no read, write], normal write (S1, 55k) read at 12.5 h " in s5
    )
    assert "one lifetime between 12.5 h and 13.5 h explains both" in s5
    assert "did not match" not in s5 and "3 of 4 planned delays agree" in s5


def shift_prewarm(r, hours: float) -> None:
    """Prewarmed entries of the runner's fake live `hours` longer (or shorter) than ordinary writes."""
    create = r.client._create

    def shifted(**request):
        out = create(**request)
        if request["prompt_cache_options"].get("prewarm"):
            scope = (request["model"], request["prompt_cache_key"])
            for key, (exp, ttl) in r.client.cache.items():
                if key[:2] == scope:
                    r.client.cache[key] = (exp + hours * research.H, ttl)
        return out

    r.client.responses.create = shifted


def test_a_late_prewarm_read_that_missed_like_its_control_is_not_counted_as_agreement(tmp_path: Path, monkeypatch):
    # Ordinary writes live 12 h, prewarmed entries 12.9 h; the prewarm read planned at 12.5 h goes out at 13.5 h, so
    # both miss although the prewarmed entry was still alive at 12.5 h.
    r = natural_lifetime_runner(tmp_path / "run", monkeypatch, 12, read_extends=False)
    shift_prewarm(r, 0.9)
    request = research.Runner.request

    def late(self, run_id, step):
        if step["probe"] == "S5-prewarm-12.5h" and step["action"] == "read":
            r.clock.now += research.H
        return request(self, run_id, step)

    monkeypatch.setattr(research.Runner, "request", late)
    assert r.run({"S1", "S5"}) == 0
    s5 = section((tmp_path / "run" / "REPORT.md").read_text(), "S5")
    assert (
        "planned 12.5h: prewarmed entry read at 13.5 h [no read, write], normal write (S1, 55k) read at 12.5 h "
        "[no read, write] (not counted: the same outcome possibly more than 0.25 h apart)." in s5
    )
    assert "3 of 4 planned delays agree" in s5 and "inconclusive" in s5 and "matched" not in s5


def test_prewarmed_entries_that_die_sooner_than_normal_writes_do_not_match(tmp_path: Path, monkeypatch):
    # A fake whose prewarmed entries live 12 h while ordinary writes live 13.1 h: at 12.5 h only S1 hits.
    r = natural_lifetime_runner(tmp_path / "run", monkeypatch, 13.1, read_extends=False)
    shift_prewarm(r, -1.1)
    assert r.run({"S1", "S5"}) == 0
    s5 = section((tmp_path / "run" / "REPORT.md").read_text(), "S5")
    assert (
        "planned 12.5h: prewarmed entry read at 12.5 h [no read, write], normal write (S1, 55k) read at 12.5 h " in s5
    )
    assert "their lifetimes differ" in s5 and "did not match normal writes" in s5


def test_s7_reports_zero_successful_replicas_as_observed():
    failed = [rec("S7", "parallel", 0, error="provider error 500", replica=i) for i in range(5)]
    lines = research.implications("S7", failed)
    assert any("None of the 5 parallel cold requests succeeded" in line for line in lines)
    assert not any("write was billed" in line for line in lines)
    none_written = [rec("S7", "parallel", 0, cached=1, replica=i) for i in range(5)]
    assert research.implications("S7", none_written)[0].startswith("0 of 5 successful parallel cold requests billed")
    one_write = [rec("S7", "parallel", 0, written=1, replica=0)] + [
        rec("S7", "parallel", 0, error="timeout", replica=i) for i in range(1, 5)
    ]
    lines = research.implications("S7", one_write)
    assert (
        "1 of 1 successful parallel cold requests billed a write; 0 read from the cache; 4 of 5 copies failed." in lines
    )
    # A retry may have found the entry warm: the counts stay, marked as such.
    retried = [
        rec("S7", "parallel", 0, written=int(i == 0), cached=int(i > 0), replica=i, retry=True) for i in range(5)
    ]
    lines = research.implications("S7", retried)
    assert lines[1].startswith("1 of 5 successful parallel cold requests billed a write; 4 read from the cache")
    assert lines[0].startswith("The parallel step was sent again after an interrupted attempt")


class Failing:
    """A client whose every request fails with `error`, e.g. a timeout after the request may have arrived, or, with
    NO_USAGE, returns an SDK response without `usage` (the SDK types allow it)."""

    def __init__(self, error):
        self.error, self.calls, self.responses = error, [], self

    @property
    def input_tokens(self):
        return self

    def count(self, **request):  # the count endpoint fails alike; a NO_USAGE client counts nothing either
        raise self.error if isinstance(self.error, Exception) else openai.APIConnectionError(request=REQUEST)

    def create(self, **request):
        self.calls.append(request)
        if self.error is NO_USAGE:
            return Response.model_construct(id="resp_x", object="response", status="failed", output=[], usage=None)
        raise self.error


REQUEST = httpx.Request("POST", "https://api.openai.com/v1/responses")
TIMEOUT = openai.APITimeoutError(request=REQUEST)
NO_USAGE = object()


def failing_runner(run_dir: Path, error: Exception, clock=None):
    clock = clock or research.VirtualClock(START)
    client = Failing(error)
    return research.Runner(run_dir, client, "gpt-6-luna", 10.0, clock, clock.sleep, dry_run=True), client


def s2_estimate(r) -> float:
    state = r.load_or_create({"S2"})
    return r.estimate(r.request(state["run_id"], state["steps"][0]))


@pytest.mark.parametrize("error", [TIMEOUT, NO_USAGE], ids=["timeout", "no-usage"])
def test_an_ambiguous_failure_is_charged_at_the_estimate_and_stops_the_next_call(tmp_path: Path, error):
    run_dir = tmp_path / "run"
    r, client = failing_runner(run_dir, error)
    est = s2_estimate(r)  # every S2 request has the same size
    r.max_usd = 1.5 * est
    assert r.run({"S2"}) == 2
    assert len(client.calls) == 1
    state = json.loads((run_dir / "schedule.json").read_text())
    assert state["spent_usd"] == pytest.approx(est) and state["stopped"].startswith("--max-usd guard")
    failed = records(run_dir)[0]
    assert failed["error"] and failed["cost_usd"] == pytest.approx(est) and failed["cost_estimated"]
    assert "(estimate: billing unknown)" in (run_dir / "REPORT.md").read_text()
    # On resume the estimate stays in the reconciled spend: a healthy client still gets no request.
    r2, fake = runner(run_dir, max_usd=1.5 * est, clock=research.VirtualClock(START + research.H))
    assert r2.run({"S2"}) == 2 and fake.calls == []
    assert json.loads((run_dir / "schedule.json").read_text())["spent_usd"] == pytest.approx(est)


def test_a_refused_request_is_not_charged(tmp_path: Path):
    refused = openai.BadRequestError("bad request", response=httpx.Response(400, request=REQUEST), body=None)
    r, client = failing_runner(tmp_path / "run", refused)
    r.max_usd = 1.5 * s2_estimate(r)
    assert r.run({"S2"}) == 0 and len(client.calls) == 10
    assert r.spent == 0 and not any(rec.get("cost_usd") for rec in records(tmp_path / "run"))


@pytest.mark.parametrize("error", [TIMEOUT, NO_USAGE], ids=["timeout", "no-usage"])
def test_smoke_charges_an_ambiguous_failure(tmp_path: Path, error):
    r, client = failing_runner(tmp_path / "s", error)
    est = r.estimate(
        r.request("abcdef012345", {"action": "write", "ttl": "12h", "probe": "smoke", "prefix": [["smoke", 2_000]]})
    )
    r.max_usd = 1.5 * est
    result = research.smoke(r, "abcdef012345")
    assert result["stopped"].startswith("--max-usd guard") and len(client.calls) == 1
    assert result["spent_usd"] == pytest.approx(est)


def test_the_live_client_makes_one_transport_attempt(tmp_path: Path, monkeypatch):
    assert provider.make_client("openai", "sk-test-key", "http://127.0.0.1:9", retries=0).max_retries == 0
    seen = {}

    def fake_make_client(name, key, url, retries=2):
        seen["retries"] = retries
        raise provider.ProviderError("stop here")

    monkeypatch.setattr(provider, "make_client", fake_make_client)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    assert research.main(["--run-dir", str(tmp_path / "x"), "--scenarios", "S2"]) == 1
    assert seen["retries"] == 0


def test_four_valid_double_misses_are_no_canary_stand_in():
    double_miss = ({}, MISS)
    lines = research.implications("S3", [r for t in research.CANARY_TS for r in canary(t, *double_miss)])
    assert all(pair_line(lines, t).endswith(": agree (both gone).") for t in research.CANARY_TS)
    assert any("4 of 4 scheduled pairs" in x and "long entry was gone at every pair" in x for x in lines)
    assert not any("could stand in" in x for x in lines)


def test_an_s6_tail_replayed_after_an_interruption_makes_no_billing_claim(tmp_path: Path, monkeypatch):
    run_dir = tmp_path / "run"
    r, fake = runner(run_dir)
    request, call = research.Runner.request, research.Runner.call

    def late_tail(self, run_id, step):  # the first tail goes out 13 h after the write, the entry has expired
        if step["action"] == "tail" and self.clock() < START + 13 * research.H:
            r.clock.now = START + 13 * research.H
        return request(self, run_id, step)

    def crash_after_first_tail(self, req, estimate, **kw):  # it writes the prefix again, then its record is lost
        out = call(self, req, estimate, **kw)
        if len(fake.calls) == 2:
            raise Crash
        return out

    monkeypatch.setattr(research.Runner, "request", late_tail)
    monkeypatch.setattr(research.Runner, "call", crash_after_first_tail)
    with pytest.raises(Crash):
        r.run({"S6"})
    assert fake.calls and fake.calls[-1]  # the lost tail reached the fake
    monkeypatch.setattr(research.Runner, "call", call)
    resumed = research.Runner(run_dir, fake, "gpt-6-luna", 10.0, r.clock, r.clock.sleep, dry_run=True)
    assert resumed.run({"S6"}) == 0
    tails = [x for x in records(run_dir) if x["action"] == "tail"]
    assert [bool(x.get("retry")) for x in tails] == [True, False] and all(x["usage"]["cached"] for x in tails)
    text = section((run_dir / "REPORT.md").read_text(), "S6")
    lines = [x for x in text.splitlines() if x.startswith("- tail at")]
    assert len(lines) == 2 and all("may come from a lost write" in x and "cost $" in x for x in lines)
    assert "not billed again" not in text and "(replayed after an interrupted attempt)" in text
    assert "(estimate: billing unknown)" not in text  # every saved record has its usage; the lost one is in the spend
    lost = [e for e in research.load_journal(run_dir) if e.get("pending") and e["step"] == tails[0]["step"]]
    assert len(lost) == 2 and resumed.spent == pytest.approx(
        sum(x["cost_usd"] for x in records(run_dir)) + lost[0]["estimate_usd"]
    )


def test_an_s6_tail_that_rewrote_an_expired_prefix_is_not_billed_to_the_tail():
    s6 = [rec("S6", "write", 0, written=55_000), rec("S6", "tail", 13, written=55_000, uncached=0)]
    line = next(x for x in research.implications("S6", s6) if x.startswith("tail"))
    assert "past the documented 12h minimum: it may simply have expired" in line
    within = [s6[0], rec("S6", "tail", 0.5, written=55_000, uncached=0)]
    line = next(x for x in research.implications("S6", within) if x.startswith("tail"))
    assert "billed again as a write within the documented minimum" in line


def test_a_short_read_delayed_past_the_long_entrys_minimum_cannot_show_that_it_is_gone():
    long, short_hit = {"prefix_key": "S3B-13h+S3B-13h+"}, {"cached": 5_000, "tokens": 5_000}
    late = START + 12.75 * research.H  # the short read planned at 11 h went out after the long entry's minimum
    delayed = {"actual_ts": late, "actual_utc": research._iso(late), "hours_after_write": 12.75}
    rows = trial("S3B", 13, short_hit, MISS | long, MISS | long, early_kw=delayed)
    lines = research.implications("S3", rows)
    assert "B: short read at 12.75 h after the write (S3B-13h): read." in lines  # both raw outcomes stay
    assert "B: long read at 13 h after the write (S3B-13h): no read, write." in lines
    verdict = next(x for x in lines if x.startswith("B: end point 13 h"))
    assert f"went out at {research._iso(late)}, up to 12.75 h after the tested entry's observed write" in verdict
    assert "past the documented minimum" in verdict and verdict.endswith("cannot tell.")
    assert not any("keep `cache_read_extends_ttl = false`" in x or "was gone" in x for x in lines)
    assert any("Extension is inconclusive" in x for x in lines)
    # the timely positive control: the same outcomes after a short read at 11 h show the long entry gone
    timely = research.implications("S3", trial("S3B", 13, short_hit, MISS | long, MISS | long))
    assert any("h after the read, less than the minimum TTL: the read did not restart" in x for x in timely)
    # the short read is no read of the whole long entry, so its miss gives no advice on the setting
    assert any("B: The short read at 11 h did not keep the tested entry alive a full TTL" in x for x in timely)
    assert any("says nothing about `cache_read_extends_ttl`" in x for x in timely)
    assert not any("keep `cache_read_extends_ttl = false`" in x for x in timely)


def s5_live_row(report: str, action: str) -> str:
    return next(x for x in section(report, "S5").splitlines() if x.startswith(f"| S5-live | {action} |"))


def test_a_hit_only_prewarm_is_dated_from_the_write_it_read(tmp_path: Path):
    run_dir = tmp_path / "run"
    r, _ = runner(run_dir)
    assert r.run({"S5"}) == 0
    write, pw = (x for x in records(run_dir) if x["probe"] == "S5-live" and x["action"] in ("write", "prewarm"))
    assert pw["usage"]["cached"] and not pw["usage"]["written"]
    assert pw["write_ts"] == write["actual_ts"] and pw["hours_after_write"] == 1
    report = (run_dir / "REPORT.md").read_text()
    assert "| 1 | read |" in s5_live_row(report, "prewarm")
    assert (
        "S5-live prewarm [read], 1 h after the observed write: on a live entry it read the entry and wrote nothing."
        in report
    )


def test_a_delayed_prewarm_that_found_an_expired_entry_says_nothing_about_a_live_one(tmp_path: Path, monkeypatch):
    run_dir = tmp_path / "run"
    r, _ = runner(run_dir)
    request = research.Runner.request

    def late_prewarm(self, run_id, step):  # the prewarm planned at 1 h goes out at 13 h, after the entry expired
        if step["probe"] == "S5-live" and step["action"] == "prewarm":
            r.clock.now = START + 13 * research.H
        return request(self, run_id, step)

    monkeypatch.setattr(research.Runner, "request", late_prewarm)
    assert r.run({"S5"}) == 0
    report = (run_dir / "REPORT.md").read_text()
    assert "| 0 | no read, write |" in s5_live_row(report, "prewarm")  # it wrote a new entry
    line = next(x for x in section(report, "S5").splitlines() if x.startswith("- S5-live prewarm ["))
    assert "13 h after the observed write, past the documented 12h minimum: the entry was gone" in line
    assert "says nothing about a prewarm on a live entry" in line and "on a live entry it read" not in line


def test_s6_ages_after_a_lost_tail_count_from_the_last_observed_write(tmp_path: Path, monkeypatch):
    run_dir = tmp_path / "run"
    r, fake = runner(run_dir)
    request, call = research.Runner.request, research.Runner.call

    def late_tail(self, run_id, step):
        if step["action"] == "tail" and self.clock() < START + 13 * research.H:
            r.clock.now = START + 13 * research.H
        return request(self, run_id, step)

    def crash_after_first_tail(self, req, estimate, **kw):
        out = call(self, req, estimate, **kw)
        if len(fake.calls) == 2:
            raise Crash
        return out

    monkeypatch.setattr(research.Runner, "request", late_tail)
    monkeypatch.setattr(research.Runner, "call", crash_after_first_tail)
    with pytest.raises(Crash):
        r.run({"S6"})
    monkeypatch.setattr(research.Runner, "call", call)
    resumed = research.Runner(run_dir, fake, "gpt-6-luna", 10.0, r.clock, r.clock.sleep, dry_run=True)
    assert resumed.run({"S6"}) == 0
    text = section((run_dir / "REPORT.md").read_text(), "S6")
    rows = [x for x in text.splitlines() if x.startswith("| S6 | tail |")]
    assert len(rows) == 2  # the replay and the tail after it: neither age reads as exact
    assert all("| 13 (from the last observed write; a lost attempt may have written later) |" in x for x in rows)
    lines = [x for x in text.splitlines() if x.startswith("- tail at")]
    assert len(lines) == 2
    assert all(x.startswith("- tail at 13 h from the last observed write (a lost attempt") for x in lines)
    assert "| S6 | write |" in text and "| 0 | no read, write |" in text  # the observed write keeps its exact age


def test_s7_overlap_needs_strictly_intersecting_spans(tmp_path: Path):
    def copies(*spans):
        return [rec("S7", "parallel", 0, written=int(i == 0), replica=i) | sp for i, sp in enumerate(spans)]

    def overlap(rows) -> str:
        return next(x for x in research.implications("S7", rows) if "copies overlapped every other" in x)

    equal = copies(*({"sent_ts": START, "done_ts": START} for _ in range(5)))
    assert overlap(equal).startswith("0 of 5 copies overlapped every other copy in time, 0 did not overlap at least")
    assert "for 5 it is unknown" in overlap(equal)
    # the first copy returned exactly when the other four went out together
    touching = copies({"sent_ts": START, "done_ts": START + 10}, *({"sent_ts": START + 10, "done_ts": START + 20},) * 4)
    assert overlap(touching).startswith("0 of 5 copies overlapped every other copy in time, 0 did not")
    assert "for 5 it is unknown" in overlap(touching)
    # a serialized fake on the frozen virtual clock records the same instant for every send and return
    run_dir = tmp_path / "run"
    r, _ = runner(run_dir)
    assert r.run({"S7"}) == 0
    s7 = section((run_dir / "REPORT.md").read_text(), "S7")
    assert "0 of 5 copies overlapped every other copy in time" in s7 and "for 5 it is unknown" in s7


def test_ages_span_the_call_boundaries_of_a_slow_write(tmp_path: Path, monkeypatch):
    # Entries live 13 h and reads never extend them. The trial's write takes 7.5 min before it writes, and the
    # control's terminal read goes out 7.5 min after the trial's: the trial hits a 12.875 h old entry, the control
    # misses a 13 h old one, while dispatch times date both at 13 h.
    r = natural_lifetime_runner(tmp_path / "run", monkeypatch, 13, read_extends=False)
    create, request, slow = r.client._create, research.Runner.request, 7.5 * 60

    def slow_trial_write(**req):
        if req["prompt_cache_key"].endswith("-S2-13h") and not any(
            c["prompt_cache_key"] == req["prompt_cache_key"] for c in r.client.calls
        ):
            r.clock.now += slow
        return create(**req)

    def late_control(self, run_id, step):
        if step["probe"] == "S2-ctl-13h" and step["action"] == "read":
            r.clock.now += slow
        return request(self, run_id, step)

    r.client.responses.create = slow_trial_write
    monkeypatch.setattr(research.Runner, "request", late_control)
    assert r.run({"S2"}) == 0
    write = next(x for x in records(tmp_path / "run") if x["probe"] == "S2-13h" and x["action"] == "write")
    assert write["done_ts"] - write["sent_ts"] == slow
    text = section((tmp_path / "run" / "REPORT.md").read_text(), "S2")
    assert "terminal read at 12.88 to 13 h was [read]" in text and "was [no read, write] at 13 h" in text
    assert "across the call boundaries of both writes and both reads" in text
    assert "A read extends" not in text and "extends_ttl = true" not in text
    # the table shows the range too
    assert any(x.startswith("| S2-13h | read |") and "| 12.88 to 13 |" in x for x in text.splitlines())


def test_lifetime_and_prewarm_inferences_hold_across_the_write_span():
    slow = {"write_ts": START, "write_done_ts": START + 0.5 * research.H}  # the write took half an hour
    s1 = [rec("S1-55k-12.5h", "write", 0, written=55_000), rec("S1-55k-12.5h", "read", 12.25, cached=55_000, **slow)]
    text = " ".join(research.implications("S1", s1))
    assert "Reads hit past 12h" not in text and "No read missed before" not in text
    assert "may lie on either side of the 12h minimum (11.75 to 12.25 h)" in text
    s1[1]["usage"] |= {"cached": 0, "written": 55_000, "written_12h": 55_000}
    assert "A read missed at an age that may lie within the documented 12h minimum" in " ".join(
        research.implications("S1", s1)
    )
    # A prewarmed entry hit at 12.6 h after a write that took 0.25 h, a normal one missed at 12.5 h: one shared
    # lifetime of about 12.4 h explains both, so they do not differ.
    rows = prewarm_pair(12.5, 12.5, 12.6, MISS, FULL)
    rows[-1] |= {"write_ts": START, "write_done_ts": START + 0.25 * research.H}
    text = " ".join(research.implications("S5", [r for r in rows if r["scenario"] == "S5"], rows))
    assert "one lifetime between 12.35 to 12.6 h and 12.5 h explains both" in text
    assert "lifetimes differ" not in text


def test_a_partial_read_is_never_a_whole_entry_hit():
    # S6: the tail read 1,024 of the 54,990 tokens the write left and wrote the rest again.
    s6 = [
        rec("S6", "write", 0, written=54_990, tokens=54_990),
        rec("S6", "tail", 0.5, cached=1_024, written=53_966, uncached=0, tokens=54_990),
    ]
    line = next(x for x in research.implications("S6", s6) if x.startswith("tail"))
    assert (
        "it is not shown to have read the whole prefix (cached 1,024 of the 54,990 tokens counted up to its "
        "breakpoint, written 53,966)" in line
    )
    assert "the prefix was read" not in line
    s6[1]["usage"] |= {"cached": 54_990, "written": 0}  # the whole-prefix control
    line = next(x for x in research.implications("S6", s6) if x.startswith("tail"))
    assert "the prefix was not billed again as a write" in line
    # S3 A: four valid pairs; two long reads took 30,000 of the long entry and rewrote 25,000, two missed.
    part, short = {"cached": 30_000, "written": 25_000}, {"cached": 5_000}
    rows = [r for t in research.CANARY_TS for r in canary(t, *((short, part) if t < 12 else ({}, MISS)))]
    lines = research.implications("S3", rows)
    for t in (1, 6):
        assert pair_line(lines, t).endswith(
            "a read is not shown to have taken its whole entry (not counted: the long read is not shown to have taken "
            "its whole entry (cached 30,000 of the 55,000 tokens counted up to its breakpoint, written 25,000))."
        )
    assert pair_line(lines, 18).endswith(": agree (both gone).")
    assert any("2 of 4 scheduled pairs" in x and "insufficient data" in x for x in lines)
    assert not any("stand in for" in x or "both live" in x for x in lines)
    # S1 and S2: a partial read is no hit for the lifetime and no live entry for the extension.
    s1 = [rec("S1-55k-6h", "write", 0, written=55_000), rec("S1-55k-6h", "read", 6, **part)]
    text = " ".join(research.implications("S1", s1))
    assert "reads not shown to have taken their whole entry are left out of the lifetime: S1-55k-6h at 6 h" in text
    assert "No read missed" not in text and "reads that hit at none" in text
    text = s2(trial("S2", 13, FULL, part, MISS))
    assert "it is not shown to have read the whole entry" in text and "A read extends" not in text


def test_s7_a_zero_length_span_inside_another_is_no_overlap():
    rows = [
        rec("S7", "parallel", 0, written=1, replica=0, sent_ts=START, done_ts=START + 10),
        rec("S7", "parallel", 0, cached=1, replica=1, sent_ts=START + 5, done_ts=START + 5),
    ]
    line = next(x for x in research.implications("S7", rows) if "copies overlapped every other" in x)
    assert line.startswith("0 of 2 copies overlapped every other copy in time, 0 did not overlap at least one other")
    assert "for 2 it is unknown" in line
    rows[1] |= {"done_ts": START + 6}  # a shared second: measurable
    line = next(x for x in research.implications("S7", rows) if "copies overlapped every other" in x)
    assert line.startswith("2 of 2 copies overlapped every other copy in time")


def test_a_partial_early_read_or_a_slow_canary_read_counts_for_nothing():
    # S2: the 11 h read took 30,000 of the 55,000 the write left and wrote nothing: no touch of the whole entry.
    text = s2(trial("S2", 13, {"cached": 30_000}, FULL, MISS))
    assert "the read at 11 h is not shown to have read its whole entry (cached 30,000 of the 55,000" in text
    assert "A read extends" not in text
    # S3 A: both reads went out together, but the long one returned 10 minutes later.
    rows = canary(6, {"cached": 5_000}, {"cached": 55_000})
    rows[-1]["done_ts"] = rows[-1]["actual_ts"] + 600
    line = pair_line(research.implications("S3", rows), 6)
    assert line.endswith("agree (both live) (not counted: the reads ran up to 600 s apart, more than 300 s).")


def s4_runner(run_dir: Path, short_cached, shortfall: int = 0):
    """S4 against the fake, with every short read's usage replaced: `short_cached(input, prefix_tokens)` cached
    tokens and no write. `prefix_tokens` is the short prefix's size, measured as the provider would bill it: the
    read's input less the tail that the probe's long write showed (its input less its cached and written tokens).
    `shortfall`: every long request that reads or writes the cache reports that many fewer cached (or, when it
    writes, written) tokens, left as ordinary input; the short reads' `prefix_tokens` then fall short by as much."""
    r, _ = runner(run_dir)
    create, tails = r.client._create, {}

    def shaped(**req):
        out = create(**req)
        u, key = out.usage, req["prompt_cache_key"]
        d = u.input_tokens_details
        long = tokens(req["input"][0]["content"][0]["text"]) >= 10_000
        if long and "-S4" in key and d.cache_write_tokens:
            d.cache_write_tokens -= shortfall
            d.cache_write_tokens_details.ttl_12h_tokens -= shortfall
        elif long and "-S4" in key and d.cached_tokens:
            d.cached_tokens -= shortfall
        if d.cache_write_tokens and key not in tails:
            tails[key] = u.input_tokens - d.cached_tokens - d.cache_write_tokens
        if "-S4" in key and tokens(req["input"][0]["content"][0]["text"]) < 10_000:  # a short read
            d.cached_tokens = short_cached(u.input_tokens, u.input_tokens - tails[key])
            d.cache_write_tokens = 0
            d.cache_write_tokens_details.ttl_12h_tokens = d.cache_write_tokens_details.ttl_30m_tokens = 0
        return out

    r.client.responses.create = shaped
    assert r.run({"S4"}) == 0
    return section((run_dir / "REPORT.md").read_text(), "S4")


def test_an_s4_short_read_needs_independent_evidence_that_it_read_its_whole_prefix(tmp_path: Path):
    # 1,024 cached tokens and no write: without a short write, its own usage cannot show the rest of its prefix.
    text = s4_runner(tmp_path / "part", lambda inp, prefix: 1_024)
    for t in (1, 6):
        line = next(x for x in text.splitlines() if x.startswith(f"- A, planned {t:g} h"))
        assert (
            "(not counted: the short read is not shown to have taken its whole entry (cached 1,024, written 0; no "
            "observed request of its prefix reached the size of its breakpoint, which is at least 1,024 (the most any "
            "of them read or wrote) and at most 4,995 by the provider's count up to its breakpoint" in line
        )
    assert "stand in" not in text and "A: 0 of 4 scheduled pairs are complete and valid" in text
    verdict = next(x for x in text.splitlines() if x.startswith("- B: end point 13 h"))
    assert "the short read at 11 h is not shown to have read its whole entry (cached 1,024, written 0; no" in verdict
    assert "did not restart" not in text and "supports extension" not in text
    assert "Extension is inconclusive" in text
    # the whole-hit control: the short read takes its whole prefix and the pairs at 1 h and 6 h agree
    text = s4_runner(tmp_path / "whole", lambda inp, prefix: prefix)
    for t in (1, 6):
        line = next(x for x in text.splitlines() if x.startswith(f"- A, planned {t:g} h"))
        assert line.endswith("agree (both live).")
    # the zero-cache control: the short read missed, the long one hit
    text = s4_runner(tmp_path / "miss", lambda inp, prefix: 0)
    line = next(x for x in text.splitlines() if x.startswith("- A, planned 1 h"))
    assert line.endswith("disagree.")


@pytest.mark.parametrize("shortfall", [3_978, 200])
def test_s4_requests_that_all_stop_short_of_their_breakpoints_count_for_nothing(tmp_path: Path, shortfall: int):
    # Every long request that reads or writes leaves `shortfall` tokens of its prefix uncached, and every short read
    # caches its prefix less as much (3,978: about 1,024 of 5,002): all requests are equally incomplete, and 200 tokens
    # fit in what a tail could hold, so neither comparing them nor their uncached input shows that any reached its
    # breakpoint; only the provider's count up to the breakpoint does.
    text = s4_runner(tmp_path / "short", lambda inp, prefix: prefix, shortfall=shortfall)
    for t in (1, 6, 12.5, 18):
        line = next(x for x in text.splitlines() if x.startswith(f"- A, planned {t:g} h"))
        assert (
            "(not counted: no original write billed in its TTL tier that reached its breakpoint was recorded)." in line
        )
    assert "stand in" not in text and "A: 0 of 4 scheduled pairs are complete and valid" in text
    verdict = next(x for x in text.splitlines() if x.startswith("- B: end point 13 h"))
    assert (
        "no write of the tested prefix billed in the 12h tier that reached its breakpoint was recorded for the trial"
        in verdict
    )
    assert "did not restart" not in text and "supports extension" not in text
    assert "Extension is inconclusive" in text
    # the control: requests that reach their breakpoints, and the same reads count
    text = s4_runner(tmp_path / "whole", lambda inp, prefix: prefix)
    for t in (1, 6):
        assert next(x for x in text.splitlines() if x.startswith(f"- A, planned {t:g} h")).endswith(
            "agree (both live)."
        )


def test_a_partial_tail_write_neither_rebills_nor_shrinks_the_prefix():
    write = rec("S6", "write", 0, written=55_000, uncached=0)
    rewrote = rec("S6", "tail", 0.5, written=1_024, uncached=0)  # wrote just 1,024 tokens
    read = rec("S6", "tail", 1, cached=1_024, uncached=0)  # then read just those 1,024
    lines = [x for x in research.implications("S6", [write, rewrote, read]) if x.startswith("tail")]
    assert "it wrote 1,024 tokens and did not reach the 55,000 tokens counted up to its breakpoint" in lines[0]
    assert "billed again" not in lines[0]
    assert "it is not shown to have read the whole prefix (cached 1,024 of the 55,000 tokens counted" in lines[1]
    assert "the prefix was not billed again" not in lines[1]
    # the controls: a tail that writes the whole prefix again, and one that reads all of it
    rewrote["usage"] |= {"written": 55_000, "written_12h": 55_000}
    read["usage"]["cached"] = 55_000
    lines = [x for x in research.implications("S6", [write, rewrote, read]) if x.startswith("tail")]
    assert "the prefix was billed again as a write within the documented minimum" in lines[0]
    assert "the prefix was not billed again as a write" in lines[1]


def test_a_partial_rewrite_does_not_date_the_entry_at_the_breakpoint():
    step = {"probe": "S6", "prefix": [["S6", 55_000]], "action": "tail"}
    write = rec("S6", "write", 0, written=55_000, done_ts=START + 60)
    partial = rec("S6", "tail", 1, written=1_024)  # wrote 1,024 tokens: the 55,000-token entry is still the write's
    assert research._write_span([write, partial], step, (0, 0)) == (START, START + 60)
    partial["usage"] |= {"cached": 1_024, "written": 53_976}  # read the start and wrote up to the breakpoint
    assert research._write_span([write, partial], step, (0, 0)) == (partial["actual_ts"], partial["actual_ts"])


@pytest.mark.parametrize("cover", [1_024, 54_800])
def test_a_write_short_of_its_breakpoint_is_no_original_write_and_no_rebill(cover: int):
    # Every partial request below covers `cover` of the 55,000 tokens up to its breakpoint; 54,800 leaves 200 uncached
    # prefix tokens, few enough to pass for a tail.
    rest = 55_000 - cover
    # S2: the trial wrote and read `cover` of 55,007 input tokens, its control wrote all 55,000: not comparable.
    part = {"cached": cover, "tokens": 55_007, "breakpoint_tokens": 55_000}
    rows = trial("S2", 13, part, part, MISS)
    rows[0]["usage"] |= {"input": 55_007, "written": cover, "written_12h": cover}
    text = s2(rows)
    assert (
        "no write of the tested prefix billed in the 12h tier that reached its breakpoint was recorded for the trial"
        in text
    )
    assert "supports extension" not in text and "did not restart" not in text
    assert "The read at 11 h supports extension" in s2(trial("S2", 13, FULL, FULL, MISS))  # the whole-write control
    # S6: the original write, the first tail's write and the second tail's read all cover 1,024 of 55,000 tokens.
    s6 = [
        rec("S6", "write", 0, written=cover),
        rec("S6", "tail", 0.5, written=cover, uncached=rest),
        rec("S6", "tail", 1, cached=cover, uncached=rest),
    ]
    lines = [x for x in research.implications("S6", s6) if x.startswith("tail")]
    assert all("the write that dates the entry it met (the latest of the prefix) was not observed" in x for x in lines)
    assert not any("billed again" in x or "billed as ordinary input" in x for x in lines)
    s6[0]["usage"] |= {
        "written": 55_000,
        "written_12h": 55_000,
    }  # the control: an original write that reached its breakpoint
    s6[1]["usage"] |= {"written": 55_000, "written_12h": 55_000}
    s6[2]["usage"]["cached"] = 55_000
    lines = [x for x in research.implications("S6", s6) if x.startswith("tail")]
    assert "the prefix was billed again as a write within the documented minimum" in lines[0]
    assert "the prefix was not billed again as a write" in lines[1]
    # S5-live: after a whole write, the prewarm read nothing and wrote 1,024 of 55,000 tokens.
    live = [rec("S5-live", "write", 0, written=55_000), rec("S5-live", "prewarm", 1, written=cover)]
    line = next(x for x in research.implications("S5", live) if x.startswith("S5-live prewarm ["))
    assert f"it wrote {cover:,} tokens but is not shown to have reached its breakpoint" in line
    assert "wrote it again" not in line and "wrote a new one" not in line
    live[1]["usage"] |= {
        "written": 55_000,
        "written_12h": 55_000,
    }  # the control: a prewarm that wrote the whole entry again
    line = next(x for x in research.implications("S5", live) if x.startswith("S5-live prewarm ["))
    assert "within the documented minimum: it found no entry and wrote it again" in line
    # S1: a read after a write of 1,024 of 55,000 tokens is left out of the lifetime of a 55,000-token entry.
    s1 = [rec("S1-55k-6h", "write", 0, written=cover), rec("S1-55k-6h", "read", 6, cached=cover)]
    text = " ".join(research.implications("S1", s1))
    assert "1 reads (S1-55k-6h) are left out of the lifetime" in text and "No read missed" not in text


def test_the_same_usage_is_a_whole_prefix_only_against_the_providers_count(tmp_path: Path):
    # Every request of the trial read or wrote 54,800 of 55,007 input tokens: either a whole 54,800-token prefix and
    # a 207-token tail, or a 55,000-token prefix that left 200 tokens uncached. No bound on the uncached input can tell
    # the two apart; the provider's count up to the breakpoint (`breakpoint_tokens`) decides, and without it nothing is
    # decided.
    def report(count: int | None) -> str:
        rows = trial("S2", 13, {"cached": 54_800}, {"cached": 54_800}, MISS)
        for r in rows:
            if r["probe"] == "S2-13h":
                r["usage"]["input"], r["breakpoint_tokens"] = 55_007, count
        rows[0]["usage"] |= {"written": 54_800, "written_12h": 54_800}
        return s2(rows)

    assert "The read at 11 h supports extension" in report(54_800)
    for count in (55_000, None):
        text = report(count)
        assert "billed in the 12h tier that reached its breakpoint was recorded for the trial" in text
        assert "supports extension" not in text and "did not restart" not in text
    # the runner records the count of each request up to its breakpoint, as the fake bills its whole prefix
    r, _ = runner(tmp_path)
    assert r.run({"S2"}) == 0
    rows = [x for x in records(r.run_dir) if "error" not in x]
    assert rows and all(x["usage"]["cached"] + x["usage"]["written"] == x["breakpoint_tokens"] for x in rows)


def test_an_s3_arm_whose_entries_were_written_together_is_no_control_of_separate_writes(tmp_path: Path, monkeypatch):
    # Each S3 B trial's separate short write is refused, so its long write writes both boundaries at once; such
    # entries live 24 h in this fake, the controls' separately written ones 12 h, and no read refreshes anything.
    call = research.Runner.call

    def refuse_trial_short_writes(self, req, estimate, timed=False):
        key, blocks = req["prompt_cache_key"], req["input"][0]["content"]
        if "-S3B-" in key and "-S3B-ctl-" not in key and len(blocks) == 1 and self.clock() < START + 60:
            now = self.clock()
            return {"error": "provider error 400: refused", "seconds": 0.0, "sent_ts": now, "done_ts": now}
        return call(self, req, estimate, timed)

    lifetime = lambda key: 24 if "-S3B-" in key and "-S3B-ctl-" not in key else 12  # noqa: E731
    monkeypatch.setattr(research.Runner, "call", refuse_trial_short_writes)
    r = shaped_runner(tmp_path / "joint", lifetime, None)
    assert r.run({"S3"}) == 0
    text = section((r.run_dir / "REPORT.md").read_text(), "S3")
    assert "in the trial its separate short write was not observed to write its whole prefix" in text
    assert "supports extension" not in text and "Extension is inconclusive" in text
    # the control: the same lifetimes with both planned writes in every arm
    monkeypatch.setattr(research.Runner, "call", call)
    r = shaped_runner(tmp_path / "separate", lifetime, None)
    assert r.run({"S3"}) == 0
    assert "B: The short read at 11 h supports extension" in (r.run_dir / "REPORT.md").read_text()


def test_an_s3_canary_whose_long_write_wrote_both_entries_is_no_pair(tmp_path: Path):
    # Each S3 A short write succeeds, then its entry is gone before the long write, which reads nothing and writes
    # both boundaries at once (4,995 + 49,986 tokens with zero cached): the two entries were prepared together, not
    # by separate writes, so no A pair is the one the plan compares.
    r, fake = runner(tmp_path / "joint")
    create = fake.responses.create

    def lose_the_short_entry(**req):
        key = req["prompt_cache_key"]
        if "-S3A-" in key and len(req["input"][0]["content"]) == 2 and fake.clock() < START + 60:
            fake.cache = {k: v for k, v in fake.cache.items() if k[1] != key}
        return create(**req)

    fake.responses.create = lose_the_short_entry
    assert r.run({"S3"}) == 0
    rows = [x for x in records(r.run_dir) if x["probe"].startswith("S3A-") and x["action"] == "write"]
    assert all(x["usage"]["cached"] == 0 and x["usage"]["written"] for x in rows if "+" in x["prefix_key"])
    text = section((r.run_dir / "REPORT.md").read_text(), "S3")
    assert text.count("(not counted: its long write was not observed to read the whole short entry") == 4
    assert "A: 0 of 4 scheduled pairs are complete and valid: insufficient data" in text
    assert "could stand in" not in text
    # the controls: the healthy S3 run, and S4, whose plan has no separate short write
    r, _ = runner(tmp_path / "separate")
    assert r.run({"S3", "S4"}) == 0
    report = (r.run_dir / "REPORT.md").read_text()
    assert "A: 2 of 4 scheduled pairs are complete and valid" in section(report, "S3")
    assert "A: 2 of 4 scheduled pairs are complete and valid" in section(report, "S4")


def test_a_write_billed_in_another_tier_qualifies_no_comparison():
    # Every request asked for 12h; the provider billed the S2 controls' writes at 30m. The trials lived 24 h without
    # a refresh, so a control of another tier is no control of the same writes.
    def billed_30m(rows: list[dict], probe: str) -> list[dict]:
        for r in rows:
            if r["probe"] == probe and r["action"] == "write":
                r["usage"] |= {"written_30m": r["usage"]["written"], "written_12h": 0}
        return rows

    text = s2(billed_30m(trial("S2", 13, FULL, FULL, MISS), "S2-ctl-13h"))
    assert (
        "no write of the tested prefix billed in the 12h tier that reached its breakpoint was recorded for the control"
        in text
    )
    assert "supports extension" not in text
    text = s2(billed_30m(trial("S2", 13, FULL, FULL, MISS), "S2-13h"))
    assert "recorded for the trial" in text and "supports extension" not in text
    # a write with no per-TTL split is of an unknown tier
    rows = trial("S2", 13, FULL, FULL, MISS)
    rows[1]["usage"] |= {"written_30m": 0, "written_12h": 0}
    assert "supports extension" not in s2(rows)
    # the control: the same writes, all billed at 12h
    assert "The read at 11 h supports extension" in s2(trial("S2", 13, FULL, FULL, MISS))
    # S1: a read of an entry written at 30m is left out of the 12h lifetime; the 12h-billed control counts
    s1 = [
        rec("S1-55k-6h", "write", 0, written=55_000, ttl="30m") | {"ttl": "12h"},
        rec("S1-55k-6h", "read", 6, cached=55_000),
    ]
    text = " ".join(research.implications("S1", s1))
    assert "1 reads (S1-55k-6h) are left out of the lifetime" in text and "not billed in the 12h tier" in text
    assert "reads that hit at none" in text
    # S5-live: after a write billed at 30m, a prewarm that wrote the entry within 12 h shows nothing about a live one
    live = [rec("S5-live", "write", 0, written=55_000, ttl="30m") | {"ttl": "12h"}]
    live.append(rec("S5-live", "prewarm", 1, written=55_000))
    line = next(x for x in research.implications("S5", live) if x.startswith("S5-live prewarm ["))
    assert "or bill all of it in the 12h tier, so it says nothing about a live entry" in line
    live[0] = rec("S5-live", "write", 0, written=55_000)  # the control: billed at 12h
    line = next(x for x in research.implications("S5", live) if x.startswith("S5-live prewarm ["))
    assert "within the documented minimum: it found no entry and wrote it again" in line
    s1[0] = rec("S1-55k-6h", "write", 0, written=55_000)
    text = " ".join(research.implications("S1", s1))
    assert "left out" not in text and "reads that hit at 6 h" in text


def test_a_tail_dated_from_a_rewrite_in_another_tier_shows_no_rebill():
    # The original write and the first tail's rewrite reached the breakpoint, but the provider billed the rewrite at
    # 30m: the second tail's entry is the 30m one, so its rewrite half an hour later may simply be that entry's expiry.
    rows = [
        rec("S6", "write", 0, written=55_000),
        rec("S6", "tail", 0.5, written=55_000, uncached=7, ttl="30m") | {"ttl": "12h"},
        rec("S6", "tail", 1, written=55_000, uncached=7, hours_after_write=0.5),
    ]
    lines = [x for x in research.implications("S6", rows) if x.startswith("tail")]
    assert "the write that dates the entry it met (the latest of the prefix) was not observed" in lines[1]
    assert "billed again" not in lines[1]
    # the control: the rewrite billed at 12h dates the second tail's rewrite inside the documented minimum
    rows[1] = rec("S6", "tail", 0.5, written=55_000, uncached=7)
    lines = [x for x in research.implications("S6", rows) if x.startswith("tail")]
    assert "the prefix was billed again as a write within the documented minimum" in lines[1]


@pytest.mark.parametrize("count", [54_800, 54_900])
def test_usage_above_the_providers_count_shows_no_whole_prefix(count: int):
    # A write and read of 54,900 tokens against a count up to the breakpoint of `count`: the count is at least the
    # size of the prefix, so 54,900 > 54,800 contradicts it and decides nothing; 54,900 of 54,900 is the control.
    agree = count == 54_900
    s1 = [
        rec("S1-55k-6h", "write", 0, written=54_900, breakpoint_tokens=count),
        rec("S1-55k-6h", "read", 6, cached=54_900, breakpoint_tokens=count),
    ]
    text = " ".join(research.implications("S1", s1))
    assert ("1 reads (S1-55k-6h) are left out of the lifetime" in text) is not agree
    assert ("No read missed before the documented 12h minimum" in text) is agree
    # S2: the same counters in both arms of an extension trial
    rows = trial("S2", 13, {"cached": 54_900}, {"cached": 54_900}, {"cached": 0, "written": 54_900})
    for r in rows:
        r["breakpoint_tokens"] = count
        if r["action"] == "write":
            r["usage"] |= {"written": 54_900, "written_12h": 54_900}
    assert ("The read at 11 h supports extension" in s2(rows)) is agree
    # S6: a tail that read more than the count is not shown to have read the whole prefix
    s6 = [
        rec("S6", "write", 0, written=54_900, breakpoint_tokens=count),
        rec("S6", "tail", 0.5, cached=54_900, uncached=7, breakpoint_tokens=count),
    ]
    (line,) = [x for x in research.implications("S6", s6) if x.startswith("tail")]
    assert ("the prefix was not billed again as a write" in line) is agree
    # S5-live: a prewarm that wrote more than the count is no partial write and no rewrite either
    live = [
        rec("S5-live", "write", 0, written=54_900, breakpoint_tokens=54_900),
        rec("S5-live", "prewarm", 1, written=54_900, breakpoint_tokens=count),
    ]
    line = next(x for x in research.implications("S5", live) if x.startswith("S5-live prewarm ["))
    assert ("found no entry and wrote it again" in line) is agree
    assert ("the usage contradicts the count" in line) is not agree and "a partial write" not in line


@pytest.mark.parametrize("sid", ["S3", "S4"])
def test_a_canary_short_read_that_wrote_first_shows_no_state_of_the_long_entry(sid: str):
    # Both writes confirmed; at 12.5 h and 18 h the short entry is gone, the short read misses and writes, and the
    # long read then misses too: that write may have displaced the still-live long entry, so these pairs are
    # observations, not evidence for the stand-in. 1 h and 6 h are healthy live pairs.
    hit, long_hit = {"cached": 5_000}, {"cached": 55_000}
    rows = [
        r
        for t in research.CANARY_TS
        for r in canary(t, *((hit, long_hit) if t < 12 else ({"written": 5_000}, MISS)), sid=sid)
    ]
    if sid == "S4":  # the long prefix written in one piece, the short one never on its own
        rows = [r for r in rows if not (r["action"] == "write" and "+" not in r["prefix_key"])]
        for r in rows:
            if r["action"] == "write":
                r["usage"] |= {"cached": 0, "written": 55_000, "written_12h": 55_000}
    lines = research.implications(sid, rows)
    for t in (12.5, 18):
        assert pair_line(lines, t).endswith(
            ": agree (both gone) (not counted: the short read, sent first, wrote 5,000 tokens, which may have "
            "displaced the entry the long read then met, so the pair does not show the state of both entries "
            "before it)."
        )
    assert all(pair_line(lines, t).endswith(": agree (both live).") for t in (1, 6))
    assert any("A: 2 of 4 scheduled pairs are complete and valid" in x for x in lines)
    assert not any("stand in for checking" in x for x in lines)
    # a short read that wrote before a whole long read still shows a live long entry: a counted disagreement
    for r in rows:
        if r["action"] == "read" and r["hours_after_write"] == 18:
            r["usage"] |= {"cached": 55_000, "written": 0, "written_12h": 0} if "+" in r["prefix_key"] else {}
    lines = research.implications(sid, rows)
    assert pair_line(lines, 18).endswith(": disagree.")
    assert any("A: 3 of 4" in x and "the canary disagreed" in x for x in lines)


@pytest.mark.parametrize("over", [True, False], ids=["one-token-over", "consistent"])
def test_a_miss_or_a_resumed_read_above_the_count_shows_no_lifetime(over: bool):
    # The original write covered exactly the 54,992 tokens the provider counts up to the breakpoint. A 6 h read that
    # cached nothing and wrote 54,993 contradicts that count: it is no miss, and no early expiry. On a run resumed
    # with the count endpoint down, a read without a count of its own that cached 54,993 is checked against the count
    # recorded for the same prefix: no whole hit, and no advice against warm-up. One token less is the control.
    n = 54_992 + over
    early = [
        rec("S1-55k-6h", "write", 0, written=54_992, tokens=54_992),
        rec("S1-55k-6h", "read", 6, written=n, tokens=54_992),
    ]
    text = " ".join(research.implications("S1", early))
    assert ("entries can die early" in text) is not over
    assert ("reads not shown to have taken their whole entry" in text) is over
    assert ("the usage contradicts the count" in text) is over
    resumed = [
        rec("S1-55k-6h", "write", 0, written=54_992, tokens=54_992),
        rec("S1-55k-6h", "read", 6, cached=n, tokens=54_992, breakpoint_tokens=None),
    ]
    text = " ".join(research.implications("S1", resumed))
    assert ("within that span the server needs no warm-up" in text) is not over
    assert ("reads not shown to have taken their whole entry" in text) is over
    assert ("the usage contradicts the count" in text) is over


@pytest.mark.parametrize("over", [True, False], ids=["one-token-over", "consistent"])
def test_the_report_classifies_no_read_whose_usage_exceeds_the_count(tmp_path: Path, over: bool):
    # A dry S1 run, then its 55k 6 h read as the provider might return it: a miss that wrote one token more than the
    # count of its prefix, and (a separate probe, as on a resumed run whose count failed) a read with no count of its
    # own that cached one token more than the count recorded for its prefix. Neither is a miss or a hit in the report.
    run_dir = tmp_path / "run"
    r, _ = runner(run_dir)
    assert r.run({"S1"}) == 0
    lines = (run_dir / "records.jsonl").read_text().splitlines()
    out = []
    for line in lines:
        e = json.loads(line)
        if not e.get("pending") and e["action"] == "read" and e["probe"] in ("S1-55k-6h", "S1-55k-3h"):
            n, u = e["breakpoint_tokens"] + over, e["usage"]
            if e["probe"] == "S1-55k-6h":
                u |= {"cached": 0, "written": n, "written_12h": n, "written_30m": 0}
            else:
                u |= {"cached": n, "written": 0, "written_12h": 0, "written_30m": 0}
                e["breakpoint_tokens"] = None
            u["input"] = max(u["input"], n)
        out.append(json.dumps(e))
    (run_dir / "records.jsonl").write_text("\n".join(out) + "\n")
    state = json.loads((run_dir / "schedule.json").read_text())
    s1 = section(research.write_report(run_dir, state).read_text(), "S1")
    assert ("A read missed before the documented 12h minimum" in s1) is not over
    assert ("S1-55k-6h at 6 h (cached 0, written" in s1) is over
    assert ("S1-55k-3h at 3 h (cached" in s1) is over
    assert ("the usage contradicts the count" in s1) is over
