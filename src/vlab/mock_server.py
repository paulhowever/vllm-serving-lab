"""A local SSE server with set delays and faults. It is a stub: no model runs behind it.

Defaults come from the command line; one request overrides them with the JSON header `X-Mock`:
ttft_ms, tpot_ms, tokens_per_event, usage, empty_first, tool_call, after_tokens, http_status and
fault = http | broken | no_done | error_event | empty_answer.

With --slots N at most N requests are served at once and the others wait in a queue, so the capacity
is known in advance: N / (ttft + (tokens - 1) * tpot) requests per second.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections.abc import Callable

from aiohttp import web

STATE = web.AppKey("state", dict)
DEFAULTS = {"ttft_ms": 0.0, "tpot_ms": 0.0, "tokens_per_event": 1, "usage": True}


def make_app(
    defaults: dict | None = None, slots: int | None = None, startup_s: float = 0.0
) -> web.Application:
    app = web.Application(client_max_size=16 * 2**20)
    app[STATE] = {
        "defaults": {**DEFAULTS, **(defaults or {})},
        "slots": asyncio.Semaphore(slots) if slots else None,
        "ready_at": time.monotonic() + startup_s,
        "stopping": False,
        "running": 0,
        "waiting": 0,
        "served": 0,
    }
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/health", health)
    app.router.add_get("/metrics", metrics)
    app.on_shutdown.append(_mark_stopping)
    return app


async def _mark_stopping(app: web.Application) -> None:
    app[STATE]["stopping"] = True


async def health(request: web.Request) -> web.Response:
    state = request.app[STATE]
    ready = time.monotonic() >= state["ready_at"] and not state["stopping"]
    return web.Response(status=200 if ready else 503)


async def models(request: web.Request) -> web.Response:
    return web.json_response({"object": "list", "data": [{"id": "mock", "object": "model"}]})


async def metrics(request: web.Request) -> web.Response:
    """The two gauges the runner reads, under the engine's names. HELP says they are simulated."""
    state = request.app[STATE]
    lines = []
    for name, value in (("running", state["running"]), ("waiting", state["waiting"])):
        lines += [
            f"# HELP vllm:num_requests_{name} Simulated by the SSE mock, no engine behind it.",
            f"# TYPE vllm:num_requests_{name} gauge",
            f'vllm:num_requests_{name}{{model_name="mock"}} {float(value)}',
        ]
    return web.Response(text="\n".join(lines) + "\n")


async def chat(request: web.Request) -> web.StreamResponse:
    state = request.app[STATE]
    body = await request.json()
    mock = {**state["defaults"], **json.loads(request.headers.get("X-Mock", "{}"))}
    if mock.get("fault") == "http":
        return web.json_response({"error": {"message": "mock fault"}}, status=mock["http_status"])
    if state["slots"] is None:
        return await _serve(request, body, mock)
    state["waiting"] += 1
    try:
        await state["slots"].acquire()
    finally:
        state["waiting"] -= 1
    try:
        return await _serve(request, body, mock)
    finally:
        state["slots"].release()


async def _serve(request: web.Request, body: dict, mock: dict) -> web.StreamResponse:
    state = request.app[STATE]
    state["running"] += 1
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    try:
        started = time.monotonic()
        await response.prepare(request)
        await _stream(response, body, mock, started, request.transport.abort)
        state["served"] += 1
    except ConnectionError:
        pass  # the client left: cancelled or timed out
    finally:
        state["running"] -= 1
    return response


async def _stream(response, body: dict, mock: dict, started: float, abort: Callable[[], None]) -> None:
    total = int(body.get("max_tokens") or 16)
    step = int(mock["tokens_per_event"])
    fault = mock.get("fault")

    async def send(choices: list, **extra) -> None:
        event = {"object": "chat.completion.chunk", "model": "mock", "choices": choices, **extra}
        event["mock_sent_s"] = time.monotonic()
        await response.write(f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode())

    def delta(content: str, finish: str | None = None) -> list:
        piece = {"content": content}
        if mock.get("tool_call") and content:
            piece = {"tool_calls": [{"index": 0, "function": {"arguments": content}}]}
        return [{"index": 0, "delta": piece, "finish_reason": finish}]

    if mock.get("empty_first"):
        await send([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
    if fault == "empty_answer":
        await send(delta("", "stop"))
        await response.write(b"data: [DONE]\n\n")
        return

    sent = 0
    while sent < total:
        count = min(step, total - sent)
        # Absolute targets: a late wake-up does not shift the tokens after it.
        last_token = sent + count - 1
        target = started + (mock["ttft_ms"] + last_token * mock["tpot_ms"]) / 1000
        await asyncio.sleep(max(0.0, target - time.monotonic()))
        if fault and sent >= mock.get("after_tokens", 0):
            if fault == "broken":
                abort()  # reset in the middle of a chunked body
                raise ConnectionResetError
            if fault == "error_event":
                await response.write(b'data: {"error": {"message": "mock engine error"}}\n\n')
            return  # no_done: the body ends cleanly, without the end marker
        words = "".join(f"слово{i} " for i in range(sent, sent + count))
        sent += count
        await send(delta(words, "length" if sent == total else None))
    if mock["usage"]:
        prompt = sum(len(m["content"].split()) for m in body["messages"])
        usage = {"prompt_tokens": prompt, "completion_tokens": total, "total_tokens": prompt + total}
        await send([], usage=usage)
    await response.write(b"data: [DONE]\n\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local SSE server with set delays. A stub, not a model.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--ttft-ms", type=float, default=100.0)
    parser.add_argument("--tpot-ms", type=float, default=10.0)
    parser.add_argument("--slots", type=int, default=None)
    parser.add_argument("--startup-s", type=float, default=0.0, help="answer /health with 503 this long")
    parser.add_argument("--shutdown-timeout", type=float, default=60.0, help="seconds to finish open streams")
    args = parser.parse_args()
    app = make_app({"ttft_ms": args.ttft_ms, "tpot_ms": args.tpot_ms}, args.slots, args.startup_s)
    web.run_app(
        app, host=args.host, port=args.port, access_log=None, shutdown_timeout=args.shutdown_timeout,
        print=lambda *a: print(*a, flush=True),
    )


if __name__ == "__main__":
    main()
