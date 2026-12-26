"""Every stream fault of the task text, over a real HTTP connection to the local mock."""

import asyncio
import json

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vlab.client import SSEParser, stream_chat
from vlab.metrics import Limits, summarize
from vlab.mock_server import make_app

LIMITS = Limits(ttft_s=2.0, tpot_s=0.045, error_share=0.01)
BODY = {"model": "mock", "messages": [{"role": "user", "content": "раз два"}], "max_tokens": 5}


def call(mock=None, body=None, **kw):
    async def go():
        server = TestServer(make_app())
        await server.start_server()
        try:
            async with aiohttp.ClientSession() as session:
                return await stream_chat(
                    session, str(server.make_url("/v1")), {**BODY, **(body or {})},
                    request_id="r1", mock=mock, **kw,
                )
        finally:
            await server.close()

    return asyncio.run(go())


def test_normal_stream():
    r = call({"ttft_ms": 60, "tpot_ms": 20})
    assert (r.status, r.output_tokens, r.token_source, r.finish_reason) == ("ok", 5, "usage", "length")
    assert r.ttft_s >= 0.060
    assert r.tpot_s == pytest.approx(0.020, abs=0.010)
    assert r.sent_s <= r.first_token_s <= r.last_token_s <= r.end_s


def test_broken_stream_is_an_error_and_not_a_short_answer():
    r = call({"fault": "broken", "after_tokens": 2})
    assert (r.status, r.content_events) == ("broken_stream", 2)
    s = summarize([r], LIMITS)
    assert (s["errors"], s["ttft_s"]["n"]) == (1, 0)


def test_clean_close_without_the_end_marker_is_also_broken():
    assert call({"fault": "no_done", "after_tokens": 2}).status == "broken_stream"


def test_empty_first_chunk_does_not_count_as_the_first_token():
    r = call({"ttft_ms": 100, "empty_first": True})
    assert r.status == "ok"
    assert r.ttft_s >= 0.100


def test_a_tool_call_is_an_answer_too():
    r = call({"ttft_ms": 60, "tpot_ms": 20, "tool_call": True})
    assert (r.status, r.output_tokens, r.content_events) == ("ok", 5, 5)
    assert r.ttft_s >= 0.060
    assert r.tpot_s == pytest.approx(0.020, abs=0.010)


def test_tokens_of_a_tool_call_are_not_guessed_from_the_text():
    r = call({"tool_call": True, "usage": False}, count_tokens=len)
    assert (r.status, r.output_tokens, r.token_source) == ("ok", None, None)


async def _parser_holds_the_start(request):
    """What vLLM does with a tool call: 16 tokens 30 ms apart, no event until the parser has seen 14 of them."""
    response = web.StreamResponse()
    await response.prepare(request)

    async def send(event):
        await response.write(f"data: {json.dumps(event)}\n\n".encode())

    for token in range(1, 17):
        await asyncio.sleep(0.030)
        if token > 14:
            delta = {"tool_calls": [{"index": 0, "function": {"arguments": "x"}}]}
            finish = "tool_calls" if token == 16 else None
            await send({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    await send({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 16}})
    await response.write(b"data: [DONE]\n\n")
    return response


def test_a_tool_call_with_a_hidden_start_gets_no_invented_timing():
    """True TTFT 0.030 s and TPOT 30 ms, over the target of 20 ms. The client sees two events at the very end."""

    async def go():
        app = web.Application()
        app.router.add_post("/v1/chat/completions", _parser_holds_the_start)
        server = TestServer(app)
        await server.start_server()
        try:
            async with aiohttp.ClientSession() as session:
                return await stream_chat(session, str(server.make_url("/v1")), BODY, request_id="r1")
        finally:
            await server.close()

    r = asyncio.run(go())
    assert (r.status, r.output_tokens, r.content_events) == ("ok", 16, 2)
    assert r.total_s >= 0.470  # the end is seen, so the whole time is known
    assert (r.ttft_s, r.ttft_from_send_s, r.tpot_s) == (None, None, None)
    s = summarize([r], Limits(ttft_s=2.0, tpot_s=0.020, error_share=0.01))
    assert (s["ok"], s["timing_hidden"], s["judged"], s["in_limits"]) == (1, 1, 0, 0)
    assert (s["ttft_s"]["n"], s["tpot_s"]["n"], s["total_s"]["n"]) == (0, 0, 1)


def test_missing_usage_without_tokenizer_is_unknown():
    r = call({"usage": False})
    assert (r.status, r.output_tokens, r.token_source, r.tpot_s) == ("ok", None, None, None)


def test_missing_usage_is_counted_by_the_tokenizer():
    r = call({"usage": False}, count_tokens=lambda text: len(text.split()))
    assert (r.output_tokens, r.token_source) == (5, "tokenizer")


def test_several_tokens_in_one_event():
    r = call({"tokens_per_event": 3, "tpot_ms": 20}, {"max_tokens": 9})
    assert (r.content_events, r.output_tokens) == (3, 9)
    assert r.tpot_s == pytest.approx((r.last_token_s - r.first_token_s) / 8)


def test_http_429():
    r = call({"fault": "http", "http_status": 429})
    assert (r.status, r.http_status, r.first_token_s) == ("http_error", 429, None)
    assert summarize([r], LIMITS)["errors_by_kind"] == {"http_429": 1}


def test_one_output_token():
    r = call({"ttft_ms": 10}, {"max_tokens": 1})
    assert (r.status, r.output_tokens, r.tpot_s) == ("ok", 1, None)
    assert summarize([r], LIMITS)["one_token_answers"] == 1


def test_cancel():
    r = call({"tpot_ms": 10}, {"max_tokens": 50}, cancel_after_events=3)
    assert (r.status, r.content_events) == ("cancelled", 3)


def test_timeout():
    r = call({"ttft_ms": 5000}, timeout_s=0.2)
    assert r.status == "timeout"
    assert r.end_s - r.sent_s < 1.0


def test_error_event_inside_the_stream():
    assert call({"fault": "error_event", "after_tokens": 1}).status == "stream_error"


def test_answer_without_text_is_an_error():
    assert call({"fault": "empty_answer"}).status == "empty_answer"


def test_nobody_listens():
    async def go():
        async with aiohttp.ClientSession() as session:
            return await stream_chat(session, "http://127.0.0.1:9/v1", BODY, request_id="r")

    assert asyncio.run(go()).status == "connect_error"


def test_parser_survives_any_split_of_the_bytes():
    raw = 'data: {"a": "привет"}\r\n\r\n: ping\n\ndata: x\ndata: y\n\ndata: [DONE]\n\n'.encode()
    want = ['{"a": "привет"}', "x\ny", "[DONE]"]
    for size in range(1, len(raw) + 1):
        parser = SSEParser()
        got = [e for i in range(0, len(raw), size) for e in parser.feed(raw[i : i + size])]
        assert got == want, size
