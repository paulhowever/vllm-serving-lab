"""How much delay the client itself adds, measured against the local stub.

The stub writes the moment of sending into every event (`mock_sent_s`). Both processes read the same
monotonic clock of one machine, so "received - sent" is the delay of the client and the loopback.
The other part is the send lag: how late a request left compared with the schedule.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import tempfile
from pathlib import Path

from vlab import stop
from vlab.launcher import Server
from vlab.load import open_loop
from vlab.metrics import percentile
from vlab.schedule import poisson_offsets

TOKENS = 128
PROMPT = "слово " * 1500  # about as many bytes as the long requests


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def measure(rate: float, duration_s: float, seed: int = 1) -> dict:
    command = ["{python}", "-m", "vlab.mock_server", "--port", "{port}", "--ttft-ms", "100", "--tpot-ms", "10"]
    server = Server(
        {"launcher": "process", "command": command, "port": free_port(), "ready_timeout_s": 20},
        "mock", Path(tempfile.mkdtemp(prefix="vlab-selfcheck-")),
    )
    offsets = poisson_offsets(rate, duration_s, seed)
    requests = [
        {
            "request_id": f"self-{i}", "load_type": "selfcheck",
            "body": {"messages": [{"role": "user", "content": f"{i} {PROMPT}"}], "max_tokens": TOKENS},
        }
        for i in range(len(offsets))
    ]
    transit: list[float] = []

    def on_event(message: dict, received: float) -> None:
        transit.append(received - message["mock_sent_s"])

    server.start([])
    try:
        result = stop.run(open_loop(server.base_url, requests, offsets, on_event=on_event, duration_s=duration_s))
    finally:
        server.stop()
    lag = [r.send_lag_s for r in result.records]
    excess = [r.ttft_s - 0.100 for r in result.records if r.status == "ok"]
    return {
        "rate_per_s": rate,
        "duration_s": duration_s,
        "requests": len(offsets),
        "ok": sum(r.status == "ok" for r in result.records),
        "events": len(transit),
        "peak_in_flight": max(s["in_flight"] for s in result.samples),
        "send_lag_ms": {"p50": percentile(lag, 50) * 1000, "p95": percentile(lag, 95) * 1000},
        "event_delay_ms": {"p50": percentile(transit, 50) * 1000, "p95": percentile(transit, 95) * 1000},
        # Everything above the set 100 ms, the stub's own lateness included: an upper bound.
        "ttft_excess_ms": {"p50": percentile(excess, 50) * 1000, "p95": percentile(excess, 95) * 1000},
    }


def check(max_rate: float, duration_s: float, limit_ms: float) -> dict:
    """Triple the highest planned rate; if the client is too slow for it, try half of the rate."""
    tried = []
    for planned in (max_rate, max_rate / 2, max_rate / 4):
        found = measure(3 * planned, duration_s)
        passed = found["ok"] == found["requests"] and found["ttft_excess_ms"]["p95"] <= limit_ms
        tried.append({**found, "planned_rate_per_s": planned, "limit_ms": limit_ms, "passed": passed})
        if passed:
            break
    return {"verified_rate_per_s": tried[-1]["planned_rate_per_s"] if tried[-1]["passed"] else 0.0, "tried": tried}


def main() -> None:
    parser = argparse.ArgumentParser(description="Delay added by the load client, against the local SSE stub.")
    parser.add_argument("--max-rate", type=float, default=20.0, help="highest planned rate; three times it is tried")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--limit-ms", type=float, default=20.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    found = check(args.max_rate, args.duration, args.limit_ms)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(found, indent=2) + "\n")
    print(json.dumps(found, indent=2))
    sys.exit(0 if found["verified_rate_per_s"] == args.max_rate else 1)


if __name__ == "__main__":
    main()
