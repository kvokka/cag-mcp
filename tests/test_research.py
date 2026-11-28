"""The cache research harness in --dry-run: the whole schedule against the fake client."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cache_ttl_run", ROOT / "research/cache_ttl/run.py")
research = importlib.util.module_from_spec(spec)
spec.loader.exec_module(research)


def records(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "records.jsonl").read_text().splitlines()]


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
    assert "DRY RUN" in report and "Steps done: 115 of 115." in report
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


def test_smoke_dry_run(tmp_path: Path, capsys):
    assert research.main(["--dry-run", "--smoke", "--run-dir", str(tmp_path)]) == 0
    result = json.loads((tmp_path / "smoke.json").read_text())
    assert all(result["checks"].values()) and result["lowest_reasoning_effort_accepted"] == "none"
    assert "PASS" in capsys.readouterr().out
