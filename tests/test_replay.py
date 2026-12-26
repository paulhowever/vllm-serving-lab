"""The replay server answers with a recorded text at recorded moments, matched by a hash of the request."""

import asyncio

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

from vlab.client import stream_chat
from vlab.mock_server import make_app
from vlab.replay_server import drift, make_replay_app, record, request_key

BODY = {
    "model": "any", "messages": [{"role": "user", "content": "Сколько стоит продление?"}],
    "max_tokens": 6, "temperature": 0,
}


def test_key_ignores_what_does_not_change_the_answer():
    same = {**BODY, "model": "other", "stream": True, "stream_options": {}, "cache_salt": "x"}
    assert request_key(BODY) == request_key(same)
    assert request_key(BODY) != request_key({**BODY, "max_tokens": 7})
    assert request_key(BODY) != request_key({**BODY, "messages": [{"role": "user", "content": "Другое"}]})


@pytest.fixture(scope="module")
def replayed(tmp_path_factory):
    path = tmp_path_factory.mktemp("trace") / "trace.jsonl"

    async def go():
        origin = TestServer(make_app({"ttft_ms": 150, "tpot_ms": 30}))
        await origin.start_server()
        requests = [{"request_id": "a", "load_type": "dialog_replay", "body": BODY}]
        await record(str(origin.make_url("/v1")), requests, path, label="проверка на заглушке")
        await origin.close()

        replay = TestServer(make_replay_app(path))
        await replay.start_server()
        url = str(replay.make_url("/v1"))
        async with aiohttp.ClientSession() as session:
            texts = []
            seen = await stream_chat(
                session, url, BODY, request_id="b",
                on_event=lambda m, t: texts.extend(c["delta"].get("content", "") for c in m.get("choices", [])),
            )
            unknown = await stream_chat(session, url, {**BODY, "max_tokens": 9}, request_id="c")
            async with session.post(f"{url}/chat/completions", json=BODY) as response:
                plain = await response.json()
        moved = await drift(url, path)
        await replay.close()
        return seen, "".join(texts), unknown, plain, moved

    return asyncio.run(go())


def test_text_and_timing_come_from_the_recording(replayed):
    seen, text, *_ = replayed
    assert text == "".join(f"слово{i} " for i in range(6))
    assert seen.output_tokens == 6
    assert seen.ttft_s == pytest.approx(0.150, abs=0.04)
    assert seen.tpot_s == pytest.approx(0.030, abs=0.01)


def test_an_unknown_request_is_an_error_not_an_invented_answer(replayed):
    unknown = replayed[2]
    assert (unknown.status, unknown.http_status) == ("http_error", 404)


def test_answer_without_streaming_waits_the_recorded_time(replayed):
    plain = replayed[3]
    assert plain["choices"][0]["message"]["content"].startswith("слово0")
    assert plain["usage"]["completion_tokens"] == 6


def test_drift_is_measured(replayed):
    moved = replayed[4]
    assert moved["requests"] == 1
    assert abs(moved["total_ms"]["p95"]) < 40


def test_a_tool_call_is_not_recorded_as_an_empty_answer(tmp_path):
    async def go():
        origin = TestServer(make_app({"ttft_ms": 5, "tpot_ms": 1, "tool_call": True}))
        await origin.start_server()
        requests = [{"request_id": "a", "load_type": "dialog_replay", "body": BODY}]
        saved = await record(str(origin.make_url("/v1")), requests, tmp_path / "trace.jsonl", label="x")
        await origin.close()
        return saved

    assert asyncio.run(go()) == 0
