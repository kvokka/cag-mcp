import threading
from pathlib import Path

from cag_mcp import store
from cag_mcp.engine import Engine
from cag_mcp.fake import FakeClient, tokens
from cag_mcp.provider import Usage, cost_usd, prices_for, usage_of

from .conftest import PROJECT_TOML, write

H = 3600


def make_snapshot(tmp_path: Path) -> store.Snapshot:
    return store.build(tmp_path / "c", {"a.md": "x" * 8000}, "gpt-6-luna", "12h", now=1000.0)


def test_ledger_updates_from_usage(tmp_path: Path):
    snap = make_snapshot(tmp_path)
    lg = snap.ledger()
    assert lg.last_write is None and not lg.alive(1000.0, False) and lg.ratio() == 4.0

    lg = snap.record(Usage(input=2100, written=2000, written_12h=2000, output=30), False, "12h", 8400, now=2000.0)
    assert (lg.last_write, lg.last_read, lg.requests) == (2000.0, None, 1)
    assert lg.bytes_per_token == 4.0 and lg.tokens["written"] == 2000 and lg.tokens["uncached"] == 100
    assert lg.last_request == {
        "uncached": 100,
        "cached": 0,
        "written": 2000,
        "written_30m": 0,
        "written_12h": 2000,
        "output": 30,
    }
    assert (lg.mismatch_alive_not_read, lg.mismatch_dead_but_read) == (0, 0)

    lg = snap.record(Usage(input=2050, cached=2000, output=10), True, "12h", 8200, now=3000.0)
    assert lg.last_read == 3000.0 and lg.last_write == 2000.0 and lg.bytes_per_token == 4.0  # ratio from 1st only
    assert lg.tokens["cached"] == 2000 and lg.tokens["uncached"] == 150 and lg.tokens["output"] == 40
    assert snap.ledger() == lg  # persisted


def test_prediction_and_mismatch_counts(tmp_path: Path):
    snap = make_snapshot(tmp_path)
    snap.record(Usage(input=2000, written=2000), False, "30m", 8000, now=0.0)
    lg = snap.ledger()
    assert lg.alive(29 * 60, False) and not lg.alive(31 * 60, False)
    snap.record(Usage(input=2000, cached=2000), True, "30m", 8000, now=20 * 60)
    lg = snap.ledger()
    assert not lg.alive(45 * 60, False) and lg.alive(45 * 60, True)  # cache_read_extends_ttl
    lg = snap.record(Usage(input=2000), True, "30m", 8000, now=21 * 60)  # predicted alive, nothing read
    lg = snap.record(Usage(input=2000, cached=2000), False, "30m", 8000, now=60 * 60)  # predicted dead, read
    assert (lg.mismatch_alive_not_read, lg.mismatch_dead_but_read) == (1, 1)


def test_usage_of_reads_the_sdk_fields_and_cost():
    fake = FakeClient(clock=lambda: 0.0)
    prefix = "p" * 8000
    req = {"input": [{"role": "developer", "content": prefix}, {"role": "user", "content": "Question: q"}]}
    u1 = usage_of(fake.responses.create(**req, prompt_cache_options={"ttl": "12h"}))
    assert u1.written == u1.written_12h == 2000 and u1.cached == 0
    u2 = usage_of(fake.responses.create(**req, prompt_cache_options={"ttl": "12h"}))
    assert u2.cached == 2000 and u2.written == 0
    luna = prices_for("gpt-6-luna")
    assert cost_usd(Usage(input=1_000_000), luna) == 0.10
    assert round(cost_usd(Usage(input=1_000_000, written=1_000_000, written_12h=1_000_000), luna), 6) == 0.25
    assert round(cost_usd(Usage(input=1_000_000, cached=1_000_000, output=1_000_000), luna), 6) == 0.51
    assert prices_for("unknown-model") is None and cost_usd(Usage(input=5), None) is None
    assert prices_for("x", {"x": {"input": 1, "cached_input": 0.1, "output": 2}}) == {
        "input": 1,
        "cached_input": 0.1,
        "output": 2,
    }


def test_cold_write_is_serialized_with_a_file_lock(project, env, clock):
    fake = FakeClient(clock=clock, delay=0.2)
    engines = [Engine(project, env=env, client_factory=lambda s: fake, clock=clock) for _ in range(5)]
    replies = []
    threads = [threading.Thread(target=lambda e=e: replies.append(e.ask("How do I install?"))) for e in engines]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(replies) == 5
    snap = store.snapshots(next((Path(env["XDG_CACHE_HOME"]) / "cag-mcp").glob("*/default")))[0]
    lg = snap.ledger()
    assert lg.requests == 5
    # Five calls went out, one paid for the write of the prefix, the other four read it.
    assert len(fake.calls) == 5
    assert lg.tokens["written"] == tokens(snap.prefix().decode())
    assert lg.tokens["cached"] == 4 * lg.tokens["written"]


def test_without_the_lock_parallel_cold_requests_each_pay_a_write(tmp_path: Path, clock):
    """Control for the test above: the fake bills a write to every concurrent cold request."""
    fake = FakeClient(clock=clock, delay=0.1)
    req = {"input": [{"role": "developer", "content": "p" * 8000}, {"role": "user", "content": "q"}]}
    usages = []
    threads = [threading.Thread(target=lambda: usages.append(usage_of(fake.responses.create(**req)))) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(1 for u in usages if u.written) == 3


def test_status_reports_ledger(engine, project):
    engine.ask("How do I install?")
    engine.ask("Who approves a hotfix?")
    text = engine.status()
    assert "2 requests" in text and "predicted alive until" in text and "estimated cost $" in text
    write(project, {".cag-mcp.toml": 'model = "mystery-model"\n' + PROJECT_TOML})
    engine.ask("How do I install?")  # a snapshot of a model without built-in prices
    assert "tokens only" in engine.status()
