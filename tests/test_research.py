"""The cache research harness in --dry-run: the whole schedule against the fake client."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from cag_mcp import provider
from cag_mcp.fake import FakeClient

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
    assert {s["probe"] for s in s4_writes} == {"S4A-1h", "S4A-6h", "S4A-12.5h", "S4A-18h", "S4B"}
    s3_long = [s for s in steps if s["scenario"] == "S3" and s["action"] == "write" and len(s["prefix"]) == 2]
    assert s3_long and all(s["breaks"] == [1, 2] for s in s3_long)
    s4b = [(s["at"] / research.H, len(s["prefix"])) for s in steps if s["probe"] == "S4B" and s["action"] == "read"]
    assert s4b == [(11, 1), (13, 2), (23, 2)]  # the short-read extension arm, no short write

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
    s4b_short = next(rec for rec in recs if rec["probe"] == "S4B" and rec["action"] == "read")
    assert s4b_short["hours_after_write"] == 11  # measured from the long write, the probe's only write
    report = (tmp_path / "run" / "REPORT.md").read_text()
    for arm in ("S3", "S4"):
        section = report.split(f"## {arm}")[1].split("## ")[0]
        assert "A, T = 1 h" in section and "B: short read at 11 h" in section and "B: long read at 13 h" in section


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
    assert r.call(req)["cost_usd"] <= r.max_usd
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
    assert r.run({"S2"}) == 0 and len(fake.calls) == 4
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
    assert len(recs) == 4 and len(research.load_records(run_dir)) == 4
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


def rec(probe: str, action: str, hours: float, cached: int = 0, written: int = 0, tokens: int = 55_000, **kw):
    scenario = probe.split("-")[0][:2]
    usage = {"input": tokens, "cached": cached, "written": written, "output": 1}
    return {
        "probe": probe,
        "scenario": scenario,
        "action": action,
        "hours_after_write": hours,
        "prefix_tokens": tokens,
        "prefix_key": probe,
        "ttl": "12h",
        "usage": usage,
        "cost_usd": 0.0,
    } | kw


def test_extension_is_attributed_only_with_the_earlier_hit_and_observed_controls():
    s2 = [rec("S2", "write", 0, written=1), rec("S2", "read", 11, cached=1), rec("S2", "read", 13, cached=1)]
    alone = " ".join(research.implications("S2", s2))
    assert "insufficient data" in alone and "a read extends" not in alone
    missed = [rec("S1-55k-14h", "read", 14.02, written=1), rec("S1-5k-14h", "read", 14, cached=1, tokens=5_000)]
    assert "a read extends the entry" in " ".join(research.implications("S2", s2, s2 + missed))
    hit = [rec("S1-55k-14h", "read", 14, cached=1)]
    assert "does not show" in " ".join(research.implications("S2", s2, s2 + hit))
    early_miss = [s2[0], rec("S2", "read", 11, written=1), rec("S2", "read", 13, cached=1)]
    assert "cannot tell" in " ".join(research.implications("S2", early_miss, early_miss + missed))
    # S4 B: the long entry hit at 13 h after a short read, with no S1 control.
    s4b = [
        rec("S4B", "write", 0, written=1),
        rec("S4B", "read", 11, cached=1, tokens=5_000, prefix_key="S4B"),
        rec("S4B", "read", 13, cached=1, prefix_key="S4B+S4B+"),
    ]
    assert "insufficient data" in " ".join(research.implications("S4", s4b))


def test_s5_pairs_by_planned_delay_despite_live_jitter():
    s1 = [rec("S1-55k-1h", "read", 0.98, cached=1), rec("S1-55k-12.5h", "read", 12.53)]
    s5 = [rec("S5-prewarm-1h", "read", 1.02, cached=1), rec("S5-prewarm-12.5h", "read", 12.49, cached=1)]
    lines = research.implications("S5", s5, s1 + s5)
    assert "planned 1h: prewarmed entry read at 1.02 h [read], normal write (S1, 55k) read at 0.98 h [read]." in lines
    assert any("did not match normal writes at 2 planned delays" in line for line in lines)
    assert any("insufficient data" in line for line in research.implications("S5", s5))


def test_s7_reports_zero_successful_replicas_as_observed():
    failed = [rec("S7", "parallel", 0, error="provider error 500", replica=i) for i in range(5)]
    lines = research.implications("S7", failed)
    assert any("None of the 5 parallel cold requests succeeded" in line for line in lines)
    assert not any("write was billed" in line for line in lines)
    none_written = [rec("S7", "parallel", 0, cached=1, replica=i) for i in range(5)]
    assert "No successful parallel request billed a write." in research.implications("S7", none_written)
