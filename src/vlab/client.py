"""One streaming chat request to an OpenAI-compatible server, with a timestamp for every event."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable

import aiohttp

from vlab.metrics import RequestRecord


class SSEParser:
    """Server-sent events from raw bytes: any split of the network chunks gives the same events."""

    def __init__(self) -> None:
        self._buffer = b""
        self._data: list[str] = []

    def feed(self, chunk: bytes) -> list[str]:
        self._buffer += chunk
        *lines, self._buffer = self._buffer.split(b"\n")
        events = []
        for raw in lines:
            line = raw.rstrip(b"\r").decode("utf-8", errors="replace")
            if not line:
                if self._data:
                    events.append("\n".join(self._data))
                    self._data = []
            elif line.startswith("data:"):
                self._data.append(line[5:].removeprefix(" "))
        return events


async def stream_chat(
    session: aiohttp.ClientSession,
    base_url: str,
    body: dict,
    *,
    request_id: str,
    scheduled_s: float | None = None,
    timeout_s: float = 60.0,
    cancel_after_events: int | None = None,
    count_tokens: Callable[[str], int] | None = None,
    on_event: Callable[[dict, float], None] | None = None,
    mock: dict | None = None,
    warmup: bool = False,
    load_type: str | None = None,
) -> RequestRecord:
    """Send the request and return its record. A failure is a status of the record, not an exception."""
    now = time.monotonic
    record = RequestRecord(
        request_id=request_id, scheduled_s=0.0, status="broken_stream", warmup=warmup, load_type=load_type
    )
    payload = {**body, "stream": True, "stream_options": {"include_usage": True}}
    headers = {"Content-Type": "application/json", "X-Request-Id": request_id}
    if mock is not None:
        headers["X-Mock"] = json.dumps(mock)
    data = json.dumps(payload, ensure_ascii=False).encode()
    text: list[str] = []
    called_tool = False
    parser = SSEParser()
    previous: float | None = None

    record.sent_s = now()
    record.scheduled_s = record.sent_s if scheduled_s is None else scheduled_s
    try:
        async with (
            asyncio.timeout(timeout_s),
            session.post(f"{base_url}/chat/completions", data=data, headers=headers) as response,
        ):
            if response.status != 200:
                record.status, record.http_status = "http_error", response.status
                record.error = (await response.text())[:300]
                return record
            async for chunk in response.content.iter_any():
                received = now()
                for event in parser.feed(chunk):
                    if event == "[DONE]":
                        record.status = "ok"
                        break
                    message = json.loads(event)
                    if on_event is not None:
                        on_event(message, received)
                    if "error" in message:
                        record.status, record.error = "stream_error", str(message["error"])[:300]
                        return record
                    _read_usage(record, message.get("usage"))
                    for choice in message.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("content") or delta.get("tool_calls"):
                            text.append(delta.get("content") or "")
                            called_tool = called_tool or bool(delta.get("tool_calls"))
                            record.content_events += 1
                            if record.first_token_s is None:
                                record.first_token_s = received
                            else:
                                record.max_gap_s = max(record.max_gap_s or 0.0, received - previous)
                            previous = record.last_token_s = received
                        if choice.get("finish_reason"):
                            record.finish_reason = choice["finish_reason"]
                            if record.first_token_s is not None:
                                record.last_token_s = received
                    if cancel_after_events is not None and record.content_events >= cancel_after_events:
                        record.status = "cancelled"
                        response.close()
                        return record
                if record.status == "ok":
                    break
    except TimeoutError:
        record.status = "timeout"
    except aiohttp.ClientConnectorError as error:
        record.status, record.error = "connect_error", str(error)[:300]
    except (aiohttp.ClientError, ConnectionError, json.JSONDecodeError) as error:
        record.status, record.error = "broken_stream", repr(error)[:300]
    finally:
        record.end_s = now()

    if record.status == "ok" and record.first_token_s is None:
        record.status = "empty_answer"
    if record.output_tokens is not None:
        record.token_source = "usage"
    elif record.status == "ok" and count_tokens is not None and not called_tool:  # a call is not in the text
        record.output_tokens, record.token_source = count_tokens("".join(text)), "tokenizer"
    return record


def _read_usage(record: RequestRecord, usage: dict | None) -> None:
    if not usage:
        return
    record.prompt_tokens = usage.get("prompt_tokens")
    record.output_tokens = usage.get("completion_tokens")
    record.cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
