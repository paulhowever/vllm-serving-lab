import asyncio
import itertools
import math

import pytest
from aiohttp.test_utils import TestServer

from vlab.contract import load_requests
from vlab.load import closed_loop, open_loop
from vlab.mock_server import make_app
from vlab.schedule import load_schedule, poisson_offsets, save_schedule


def request(i, max_tokens=4):
    return {
        "request_id": f"r{i}", "load_type": "short",
        "body": {"messages": [{"role": "user", "content": f"вопрос {i}"}], "max_tokens": max_tokens},
    }


def with_server(app, run):
    async def go():
        server = TestServer(app)
        await server.start_server()
        try:
            return await run(str(server.make_url("/v1")))
        finally:
            await server.close()

    return asyncio.run(go())


def test_schedule_is_seeded_and_saved(tmp_path):
    offsets = poisson_offsets(rate=5.0, duration_s=100.0, seed=3)
    assert offsets == poisson_offsets(5.0, 100.0, 3) != poisson_offsets(5.0, 100.0, 4)
    assert offsets == sorted(offsets) and offsets[0] >= 0 and offsets[-1] < 100.0
    assert abs(len(offsets) - 500) < 4 * math.sqrt(500)
    save_schedule(tmp_path / "s.json", offsets, rate=5.0, duration_s=100.0, seed=3)
    assert load_schedule(tmp_path / "s.json")["offsets_s"] == offsets


def test_gaps_look_poisson():
    offsets = poisson_offsets(10.0, 1000.0, 1)
    gaps = [b - a for a, b in itertools.pairwise(offsets)]
    mean = sum(gaps) / len(gaps)
    spread = math.sqrt(sum((g - mean) ** 2 for g in gaps) / len(gaps))
    assert spread / mean == pytest.approx(1.0, abs=0.05)


def test_open_loop_does_not_wait_for_answers():
    """One slot, 0.3 s of service, five requests at once: a closed loop would send them one by one."""
    app = make_app({"ttft_ms": 300, "tpot_ms": 0}, slots=1)
    result = with_server(app, lambda url: open_loop(url, [request(i) for i in range(5)], [0.0] * 5))
    records = sorted(result.records, key=lambda r: r.first_token_s)
    assert all(r.send_lag_s < 0.1 for r in records)
    assert [round(r.ttft_s / 0.3) for r in records] == [1, 2, 3, 4, 5]
    assert max(s["in_flight"] for s in result.samples) == 5


def test_open_loop_marks_warmup_by_the_schedule():
    result = with_server(
        make_app(), lambda url: open_loop(url, [request(i) for i in range(4)], [0.0, 0.1, 0.2, 0.3], warmup_s=0.15)
    )
    assert [r.warmup for r in sorted(result.records, key=lambda r: r.scheduled_s)] == [True, True, False, False]


def test_a_schedule_longer_than_the_set_is_refused():
    with pytest.raises(ValueError, match="requests"):
        asyncio.run(open_loop("http://127.0.0.1:9/v1", [request(0)], [0.0, 1.0]))


def test_closed_loop_keeps_the_number_of_requests_in_flight():
    app = make_app({"ttft_ms": 50, "tpot_ms": 0})
    source = (request(i) for i in range(10_000))
    result = with_server(app, lambda url: closed_loop(url, source, 4, 1.0, sample_every_s=0.1))
    assert max(s["in_flight"] for s in result.samples) == 4
    assert result.completed_per_s == pytest.approx(4 / 0.05, rel=0.25)


def test_the_server_queue_is_sampled():
    app = make_app({"ttft_ms": 600, "tpot_ms": 0}, slots=1)
    result = with_server(
        app, lambda url: open_loop(url, [request(i) for i in range(4)], [0.0] * 4, sample_every_s=0.1)
    )
    assert max(s["waiting"] for s in result.samples if s["waiting"] is not None) == 3


def test_contract_sample_is_replayed_directly():
    from pathlib import Path

    requests = load_requests(Path(__file__).parent.parent / "contract" / "sample.requests.jsonl")
    result = with_server(make_app(), lambda url: open_loop(url, requests, [0.0, 0.01, 0.02]))
    assert {(r.request_id, r.status, r.output_tokens) for r in result.records} == {
        ("req-sample-0001", "ok", 128), ("req-sample-0002", "ok", 128), ("req-sample-0003", "ok", 128),
    }
