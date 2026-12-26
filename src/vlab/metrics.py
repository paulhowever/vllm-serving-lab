"""Metric formulas. Pure functions over saved request records: no clocks, no network.

All times are seconds on one monotonic clock of the client. Latency counts from the scheduled moment,
so a client or a server that falls behind cannot hide the wait.

vLLM sends nothing while its parser is still reading the start of a tool call. When the first token of such an
answer came is unknown to the client, so it has no TTFT and no TPOT: they are counted apart, never guessed.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields

ERROR_STATUSES = frozenset(
    {"http_error", "broken_stream", "stream_error", "timeout", "connect_error", "empty_answer"}
)


@dataclass
class RequestRecord:
    request_id: str
    scheduled_s: float
    sent_s: float | None = None
    first_token_s: float | None = None  # first event with non-empty text
    last_token_s: float | None = None  # last event that carried tokens: text or finish_reason
    end_s: float | None = None
    status: str = "ok"  # ok, cancelled or one of ERROR_STATUSES
    http_status: int | None = None
    error: str | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    token_source: str | None = None  # usage, tokenizer or None when nobody could count
    cached_tokens: int | None = None
    content_events: int = 0
    max_gap_s: float | None = None  # longest pause between two events with text
    finish_reason: str | None = None
    tool_call: bool | None = None  # None in records saved before 26.12.2026: finish_reason tells
    warmup: bool = False
    load_type: str | None = None

    @property
    def timing_hidden(self) -> bool:
        """A tool call with fewer events than tokens: some tokens, the first ones included, were not shown."""
        called = self.finish_reason == "tool_calls" if self.tool_call is None else self.tool_call
        return called and (self.output_tokens is None or self.content_events < self.output_tokens)

    @property
    def ttft_s(self) -> float | None:
        if self.first_token_s is None or self.timing_hidden:
            return None
        return self.first_token_s - self.scheduled_s

    @property
    def ttft_from_send_s(self) -> float | None:
        """What `vllm bench serve` calls TTFT: it starts the clock when the request is sent."""
        if self.first_token_s is None or self.sent_s is None or self.timing_hidden:
            return None
        return self.first_token_s - self.sent_s

    @property
    def total_s(self) -> float | None:
        return None if self.end_s is None else self.end_s - self.scheduled_s

    @property
    def send_lag_s(self) -> float | None:
        return None if self.sent_s is None else self.sent_s - self.scheduled_s

    @property
    def tpot_s(self) -> float | None:
        if self.first_token_s is None or self.last_token_s is None or self.timing_hidden:
            return None
        if self.output_tokens is None or self.output_tokens < 2:
            return None
        return (self.last_token_s - self.first_token_s) / (self.output_tokens - 1)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> RequestRecord:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class Limits:
    ttft_s: float
    tpot_s: float
    error_share: float


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear interpolation between closest ranks, the default of numpy.percentile."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def distribution(values: Iterable[float | None]) -> dict:
    present = [v for v in values if v is not None]
    return {"n": len(present), "p50": percentile(present, 50), "p95": percentile(present, 95)}


def within_limits(record: RequestRecord, limits: Limits) -> bool:
    if record.status != "ok" or record.output_tokens is None:
        return False
    if record.ttft_s is None or record.ttft_s > limits.ttft_s:
        return False
    if record.output_tokens == 1:
        return True
    return record.tpot_s is not None and record.tpot_s <= limits.tpot_s


def error_kind(record: RequestRecord) -> str:
    return f"http_{record.http_status}" if record.status == "http_error" else record.status


def summarize(records: Iterable[RequestRecord], limits: Limits) -> dict:
    """Numbers of one measured point. Warm-up requests are dropped, cancelled ones only counted."""
    measured = [r for r in records if not r.warmup]
    ok = [r for r in measured if r.status == "ok"]
    errors = [r for r in measured if r.status in ERROR_STATUSES]
    finished = len(ok) + len(errors)
    hidden = sum(r.timing_hidden for r in ok)
    judged = finished - hidden
    ends = [r.end_s for r in measured if r.end_s is not None]
    window = max(ends) - min(r.scheduled_s for r in measured) if ends else 0.0
    tokens = sum(r.output_tokens or 0 for r in ok)
    good = sum(within_limits(r, limits) for r in ok)

    def per_second(amount: float) -> float | None:
        return amount / window if window > 0 else None

    return {
        "requests": len(measured),
        "ok": len(ok),
        "errors": len(errors),
        "errors_by_kind": dict(sorted(Counter(error_kind(r) for r in errors).items())),
        "error_share": len(errors) / finished if finished else None,
        "cancelled": sum(r.status == "cancelled" for r in measured),
        "finished": finished,
        "timing_hidden": hidden,
        "judged": judged,  # what TTFT, TPOT and the limits are counted on; errors stay in
        "window_s": window,
        "ok_per_s": per_second(len(ok)),
        "output_tokens": tokens,
        "output_tokens_per_s": per_second(tokens),
        "in_limits": good,
        "in_limits_share": good / judged if judged else None,
        "in_limits_per_s": per_second(good),
        "one_token_answers": sum(r.output_tokens == 1 for r in ok),
        "tokens_unknown": sum(r.output_tokens is None for r in ok),
        "token_sources": dict(sorted(Counter(r.token_source or "unknown" for r in ok).items())),
        "ttft_s": distribution(r.ttft_s for r in ok),
        "ttft_from_send_s": distribution(r.ttft_from_send_s for r in ok),
        "tpot_s": distribution(r.tpot_s for r in ok),
        "total_s": distribution(r.total_s for r in ok),
        "max_gap_s": distribution(r.max_gap_s for r in ok),
        "send_lag_s": distribution(r.send_lag_s for r in measured),
        "prompt_tokens": distribution(r.prompt_tokens for r in ok),
        "cached_tokens": sum(r.cached_tokens or 0 for r in ok),
    }
