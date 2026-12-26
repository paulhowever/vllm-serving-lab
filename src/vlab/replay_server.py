"""Record the answers of a real server with their timing and serve them again without a model.

It lets n8n on the Mac live through the timing of a remote card. The answers are recorded ones, so every
page built on it says «replay of a recorded trace» and names the label of the recording.

A recording is a JSONL file: a header line, then one line per request:
{"key", "events": [[seconds from the send, text], ...], "end_s", "usage", "finish_reason"}
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path

import aiohttp
from aiohttp import web

from vlab.client import stream_chat
from vlab.contract import BODY_FIELDS, load_requests
from vlab.metrics import percentile

TRACE = web.AppKey("trace", dict)


def request_key(body: dict) -> str:
    """Hash of the fields that decide the answer. Model name, streaming flags and cache salt do not."""
    meaning = {name: body[name] for name in BODY_FIELDS if body.get(name) is not None}
    return hashlib.sha256(json.dumps(meaning, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


async def record(base_url: str, requests: list[dict], path: Path, label: str, model: str = "mock") -> int:
    """One request at a time. Failed answers and tool calls are not written:
    a replay must not turn them into good or empty ones."""
    lines = [{"kind": "header", "label": label, "model": model}]
    async with aiohttp.ClientSession() as session:
        for request in requests:
            events: list[tuple[float, str]] = []

            def note(message: dict, received: float, events=events) -> None:
                for choice in message.get("choices") or []:
                    if piece := (choice.get("delta") or {}).get("content"):
                        events.append((received, piece))

            body = {**request["body"], "model": model}
            r = await stream_chat(session, base_url, body, request_id=request["request_id"], on_event=note)
            if r.status != "ok" or r.content_events != len(events):  # a tool call: the trace keeps only text
                continue
            lines.append(
                {
                    "key": request_key(body), "request_id": request["request_id"], "body": request["body"],
                    "events": [[t - r.sent_s, piece] for t, piece in events], "end_s": r.end_s - r.sent_s,
                    "usage": {"prompt_tokens": r.prompt_tokens, "completion_tokens": r.output_tokens},
                    "finish_reason": r.finish_reason,
                }
            )
    path.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    return len(lines) - 1


def load_trace(path: Path) -> tuple[dict, dict[str, dict]]:
    header, *rows = [json.loads(line) for line in path.read_text().splitlines()]
    return header, {row["key"]: row for row in rows}


def make_replay_app(path: Path) -> web.Application:
    header, rows = load_trace(path)
    app = web.Application(client_max_size=16 * 2**20)
    app[TRACE] = {"header": header, "rows": rows}
    app.router.add_post("/v1/chat/completions", _chat)
    app.router.add_get("/v1/models", _models)
    app.router.add_get("/health", _health)
    return app


async def _health(request: web.Request) -> web.Response:
    return web.json_response({"replay_of": request.app[TRACE]["header"]["label"]})


async def _models(request: web.Request) -> web.Response:
    return web.json_response({"object": "list", "data": [{"id": "replay", "object": "model"}]})


async def _chat(request: web.Request) -> web.StreamResponse:
    started = time.monotonic()
    body = await request.json()
    row = request.app[TRACE]["rows"].get(request_key(body))
    if row is None:
        return web.json_response({"error": {"message": "this request is not in the recording"}}, status=404)

    async def until(offset: float) -> None:
        await asyncio.sleep(max(0.0, started + offset - time.monotonic()))

    if not body.get("stream"):
        await until(row["end_s"])
        message = {"role": "assistant", "content": "".join(piece for _, piece in row["events"])}
        choice = {"index": 0, "message": message, "finish_reason": row["finish_reason"]}
        return web.json_response(
            {"object": "chat.completion", "model": "replay", "choices": [choice], "usage": row["usage"]}
        )

    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await response.prepare(request)

    async def send(choices: list, **extra) -> None:
        event = {"object": "chat.completion.chunk", "model": "replay", "choices": choices, **extra}
        await response.write(f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode())

    last = len(row["events"]) - 1
    for index, (offset, piece) in enumerate(row["events"]):
        await until(offset)
        finish = row["finish_reason"] if index == last else None
        await send([{"index": 0, "delta": {"content": piece}, "finish_reason": finish}])
    await until(row["end_s"])
    await send([], usage=row["usage"])
    await response.write(b"data: [DONE]\n\n")
    return response


async def drift(base_url: str, path: Path) -> dict:
    """How far the replay is from the recording: replayed minus recorded, in milliseconds."""
    _, rows = load_trace(path)
    first, total = [], []
    async with aiohttp.ClientSession() as session:
        for row in rows.values():
            r = await stream_chat(session, base_url, {**row["body"], "model": "replay"}, request_id=row["request_id"])
            if r.status == "ok":
                first.append((r.ttft_from_send_s - row["events"][0][0]) * 1000)
                total.append((r.end_s - r.sent_s - row["end_s"]) * 1000)
    return {
        "requests": len(total), "recorded": len(rows),
        "ttft_ms": {"p50": percentile(first, 50), "p95": percentile(first, 95)},
        "total_ms": {"p50": percentile(total, 50), "p95": percentile(total, 95)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a trace of a server or serve a recorded one.")
    commands = parser.add_subparsers(dest="command", required=True)
    rec = commands.add_parser("record")
    rec.add_argument("--base-url", required=True)
    rec.add_argument("--model", required=True)
    rec.add_argument("--requests", type=Path, required=True)
    rec.add_argument("--label", required=True, help="what answered, for example: vLLM 0.35.0, NVIDIA T4")
    rec.add_argument("--out", type=Path, required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("trace", type=Path)
    serve.add_argument("--port", type=int, default=8098)
    check = commands.add_parser("drift")
    check.add_argument("trace", type=Path)
    check.add_argument("--base-url", default="http://127.0.0.1:8098/v1")
    args = parser.parse_args()
    if args.command == "record":
        requests = load_requests(args.requests)
        saved = asyncio.run(record(args.base_url, requests, args.out, args.label, args.model))
        print(f"{saved} of {len(requests)} answers recorded")
    elif args.command == "serve":
        web.run_app(make_replay_app(args.trace), host="127.0.0.1", port=args.port, access_log=None)
    else:
        print(json.dumps(asyncio.run(drift(args.base_url, args.trace)), indent=2))


if __name__ == "__main__":
    main()
