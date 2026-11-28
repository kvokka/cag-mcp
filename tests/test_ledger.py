import threading
from pathlib import Path

import pytest

from cag_mcp import store
from cag_mcp.engine import Engine
from cag_mcp.fake import FakeClient, tokens
from cag_mcp.provider import Usage, build_request, cost_usd, prices_for, usage_of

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

    def req(*tail, cache=True):
        return build_request(model="m", prefix=prefix, tail=list(tail), ttl="12h", effort=None, cache=cache)

    u1 = usage_of(fake.responses.create(**req("Question: q")))
    assert u1.written == u1.written_12h == 2000 and u1.cached == 0
    u2 = usage_of(fake.responses.create(**req("Question: another one")))
    assert u2.cached == 2000 and u2.written == 0
    luna = prices_for("gpt-6-luna")
    assert cost_usd(Usage(input=100_000), luna) == 0.01
    assert round(cost_usd(Usage(input=100_000, written=100_000, written_12h=100_000), luna), 8) == 0.025
    assert round(cost_usd(Usage(input=100_000, cached=100_000, output=100_000), luna), 8) == 0.051
    assert prices_for("unknown-model") is None and cost_usd(Usage(input=5), None) is None
    assert prices_for("x", {"x": {"input": 1, "cached_input": 0.1, "output": 2}}) == {
        "input": 1,
        "cached_input": 0.1,
        "output": 2,
    }


def test_the_cache_boundary_is_the_end_of_the_snapshot():
    fake = FakeClient(clock=lambda: 0.0)
    prefix = "p" * 8000
    overlay = "<overlay>" + "o" * 6000 + "</overlay>"
    requests = [
        build_request(model="m", prefix=prefix, tail=tail, ttl="12h", effort=None, cache_key="k")
        for tail in (["Question: one"], [overlay, "Question: two"], ["Question: three"])
    ]
    for r in requests:
        assert r["prompt_cache_options"]["mode"] == "explicit"
        assert FakeClient.boundaries(r) == [(prefix, "12h")]  # the overlay and the question are after it
    usages = [usage_of(fake.responses.create(**r)) for r in requests]
    assert [(u.cached, u.written) for u in usages] == [(0, 2000), (2000, 0), (2000, 0)]
    # Another model or cache key does not share the entry.
    other = build_request(model="m2", prefix=prefix, tail=["Question: one"], ttl="12h", effort=None, cache_key="k")
    assert usage_of(fake.responses.create(**other)).cached == 0
    # The no-cache baseline sends no breakpoint at all and neither reads nor writes.
    plain = build_request(model="m", prefix=prefix, tail=["Question: one"], ttl="12h", effort=None, cache=False)
    assert FakeClient.boundaries(plain) == []
    assert not any("prompt_cache_breakpoint" in b for b in plain["input"][0]["content"])
    u = usage_of(fake.responses.create(**plain))
    assert (u.cached, u.written) == (0, 0)


def test_requests_above_272k_input_tokens_are_billed_at_the_long_prompt_rate():
    luna = prices_for("gpt-6-luna")
    base = cost_usd(Usage(input=272_000, cached=200_000, output=1000), luna)
    assert base == pytest.approx((72_000 * 0.10 + 200_000 * 0.01 + 1000 * 0.50) / 1e6)
    long = cost_usd(Usage(input=272_001, cached=200_000, output=1000), luna)
    assert long == pytest.approx((2 * (72_001 * 0.10 + 200_000 * 0.01) + 1.5 * 1000 * 0.50) / 1e6)
    written = cost_usd(Usage(input=300_000, written=300_000, written_12h=300_000), luna)
    assert written == pytest.approx(2 * 300_000 * 2.5 * 0.10 / 1e6)
    # A sum of standard-tier requests keeps its tier.
    assert cost_usd(Usage(input=400_000), luna, long=False) == pytest.approx(0.04)


@pytest.mark.parametrize("attempt", range(5))
def test_cold_write_is_serialized_with_a_file_lock(project, env, clock, attempt):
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
    req = build_request(model="m", prefix="p" * 8000, tail=["q"], ttl="12h", effort=None)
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


def test_a_first_read_of_an_entry_written_elsewhere_counts_as_alive(tmp_path: Path):
    snap = store.build(tmp_path / "c", {"a.md": "a\n"}, "m", "30m", now=0.0)
    lg = snap.record(Usage(input=2000, cached=2000), False, "30m", 8000, now=60.0)
    assert lg.last_write == 60.0 and lg.alive(61.0, False)


def test_writes_without_the_ttl_split_are_billed_at_their_own_request_ttl(engine):
    """Two unsplit 10,000-token Luna writes, 30m then 12h: 10,000 x 0.10 x (1.25 + 2.5) / 1M = $0.00375."""
    engine.rebuild()
    s = engine._config().corpora["default"]
    (snap,) = store.snapshots(store.corpus_dir(s.state_dir, engine.project_root, "default"))
    snap.record(Usage(input=10_000, written=10_000), False, "30m", 40_000, now=1.0)
    lg = snap.record(Usage(input=10_000, written=10_000), False, "12h", 40_000, now=2.0)
    assert (lg.tokens["written_30m"], lg.tokens["written_12h"], lg.ttl) == (10_000, 10_000, "12h")
    assert "estimated cost $0.0037" in engine.status()  # 0.00375 in binary floating point; $0.0050 before


def test_a_response_without_usage_leaves_the_cache_evidence_and_mismatch_counts_alone(engine, fake):
    from types import SimpleNamespace

    engine.ask("How do I install?")  # writes the entry
    healthy = fake.responses.create

    def without_usage(**request):
        r = healthy(**request)
        return SimpleNamespace(id=r.id, output_text=r.output_text, usage=None)

    fake.responses = SimpleNamespace(create=without_usage)
    result = engine.answer("Who approves a hotfix?")  # the live entry is read, but the response does not say so
    assert result["usage"] is None and result["cost_usd"] is None
    text = engine.status()
    assert "2 requests" in text and "usage unknown (none reported)" in text
    assert "predicted alive but nothing read 0, predicted expired but read 0" in text
    assert "(a known subtotal: 1 requests reported no usage)" in text
    (snap,) = store.snapshots(
        store.corpus_dir(engine._config().corpora["default"].state_dir, engine.project_root, "default")
    )
    lg = snap.ledger()
    assert lg.tokens["cached"] == 0 and lg.last_read is None and lg.requests_without_usage == 1

    fake.responses = SimpleNamespace(create=healthy)
    fake.cache.clear()  # control: a response whose usage reports the miss counts it
    engine.ask("Who approves a hotfix?")
    text = engine.status()
    assert "predicted alive but nothing read 1" in text and "usage unknown" not in text
