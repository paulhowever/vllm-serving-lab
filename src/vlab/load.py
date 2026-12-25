"""Two separate load modes.

open_loop    requests leave by a schedule drawn in advance, whatever the server does. The main mode.
closed_loop  a fixed number of requests in flight; a slow server slows the load down. Calibration only.
"""

from __future__ import annotations

import asyncio
import gc
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import aiohttp

from vlab.client import stream_chat
from vlab.metrics import RequestRecord
from vlab.prom import parse, total

LEAD_S = 0.2  # the first request is scheduled a little ahead, so that it is not late by construction
GAUGES = {
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "kv_usage": "vllm:kv_cache_usage_perc",
}


@dataclass
class LoadResult:
    records: list[RequestRecord]
    samples: list[dict]  # t_s from the start of the load: in_flight, running, waiting, kv_usage
    started_s: float
    measured_from_s: float
    measured_to_s: float
    completed_per_s: float  # successful answers that ended inside the measured window
    sent: int = field(default=0)


class _InFlight:
    def __init__(self) -> None:
        self.now = 0
        self.peak = 0

    def __enter__(self) -> None:
        self.now += 1
        self.peak = max(self.peak, self.now)

    def __exit__(self, *_) -> None:
        self.now -= 1

    def take_peak(self) -> int:
        peak, self.peak = self.peak, self.now
        return peak


def _session(extra: int = 0) -> aiohttp.ClientSession:
    return aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=extra), timeout=aiohttp.ClientTimeout(total=None)
    )


async def _sample(
    base_url: str, in_flight: _InFlight, started_s: float, every_s: float, samples: list[dict]
) -> None:
    url = base_url.removesuffix("/v1") + "/metrics"
    async with _session() as session:
        while True:
            row = {"t_s": time.monotonic() - started_s, "in_flight": in_flight.take_peak()}
            row |= dict.fromkeys(GAUGES)
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=every_s * 5)) as response:
                    if response.status == 200:
                        values = parse(await response.text())
                        row |= {key: total(values, name) for key, name in GAUGES.items()}
            except (aiohttp.ClientError, TimeoutError):
                pass  # the gauges stay empty for this moment; the requests themselves record the failure
            samples.append(row)
            await asyncio.sleep(max(0.0, every_s - (time.monotonic() - started_s - row["t_s"])))


async def _with_sampler(base_url, in_flight, started_s, every_s, work) -> list[dict]:
    samples: list[dict] = []
    sampler = asyncio.create_task(_sample(base_url, in_flight, started_s, every_s, samples))
    gc.collect()
    gc.disable()  # a collection pause would look like a slow token
    try:
        await work
    finally:
        gc.enable()
        sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)
    return samples


def _completed_per_s(records: list[RequestRecord], start: float, stop: float) -> float:
    done = sum(r.status == "ok" and start <= r.end_s < stop for r in records)
    return done / (stop - start) if stop > start else 0.0


async def open_loop(
    base_url: str,
    requests: list[dict],
    offsets_s: list[float],
    *,
    warmup_s: float = 0.0,
    duration_s: float | None = None,
    timeout_s: float = 60.0,
    extra_body: dict | None = None,
    count_tokens: Callable[[str], int] | None = None,
    on_event: Callable[[dict, float], None] | None = None,
    sample_every_s: float = 1.0,
) -> LoadResult:
    if len(requests) < len(offsets_s):
        raise ValueError(f"{len(offsets_s)} scheduled moments, only {len(requests)} requests")
    in_flight = _InFlight()
    started = time.monotonic() + LEAD_S

    async with _session() as session:

        async def one(request: dict, offset: float) -> RequestRecord:
            with in_flight:
                return await stream_chat(
                    session, base_url, {**request["body"], **request.get("extra", {}), **(extra_body or {})},
                    request_id=request["request_id"], scheduled_s=started + offset, timeout_s=timeout_s,
                    count_tokens=count_tokens, on_event=on_event, mock=request.get("mock"),
                    warmup=offset < warmup_s, load_type=request["load_type"],
                )

        tasks: list[asyncio.Task] = []

        async def dispatch() -> None:
            for request, offset in zip(requests, offsets_s, strict=False):
                delay = started + offset - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                tasks.append(asyncio.create_task(one(request, offset)))
            await asyncio.gather(*tasks)

        samples = await _with_sampler(base_url, in_flight, started, sample_every_s, dispatch())
        records = [task.result() for task in tasks]

    start = started + warmup_s
    stop = started + duration_s if duration_s else max((r.end_s for r in records), default=start)
    return LoadResult(records, samples, started, start, stop, _completed_per_s(records, start, stop), len(tasks))


async def closed_loop(
    base_url: str,
    requests: Iterable[dict],
    concurrency: int,
    duration_s: float,
    *,
    warmup_s: float = 0.0,
    timeout_s: float = 60.0,
    extra_body: dict | None = None,
    sample_every_s: float = 1.0,
) -> LoadResult:
    in_flight = _InFlight()
    source = iter(requests)
    records: list[RequestRecord] = []
    started = time.monotonic()
    start, stop = started + warmup_s, started + duration_s

    async with _session() as session:

        async def worker() -> None:
            while time.monotonic() < stop:
                request = next(source, None)
                if request is None:
                    raise ValueError("the closed loop ran out of requests")
                warm = time.monotonic() < start
                with in_flight:
                    record = await stream_chat(
                        session, base_url,
                        {**request["body"], **request.get("extra", {}), **(extra_body or {})},
                        request_id=request["request_id"], timeout_s=timeout_s, warmup=warm,
                        mock=request.get("mock"), load_type=request["load_type"],
                    )
                records.append(record)
                if record.status != "ok":
                    return  # a dead server would otherwise be asked again and again

        async def work() -> None:
            await asyncio.gather(*(worker() for _ in range(concurrency)))

        samples = await _with_sampler(base_url, in_flight, started, sample_every_s, work())
    return LoadResult(records, samples, started, start, stop, _completed_per_s(records, start, stop), len(records))
