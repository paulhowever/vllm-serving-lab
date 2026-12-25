"""Prometheus text format: names, values and differences between two snapshots."""

from __future__ import annotations

import re

LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{.*\})?\s+(\S+)")


def parse(text: str) -> dict[tuple[str, str], float]:
    values = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        match = LINE.match(line)
        if match:
            values[match[1], match[2] or ""] = float(match[3])
    return values


def metric_names(text: str) -> set[str]:
    return {name for name, _ in parse(text)}


def total(values: dict[tuple[str, str], float], name: str) -> float | None:
    """Sum over all label sets, None when the server does not export the metric."""
    found = [v for (n, _), v in values.items() if n == name]
    return sum(found) if found else None


def delta_sum(before: dict, after: dict, name: str) -> float | None:
    start, end = total(before, name), total(after, name)
    return None if end is None else end - (start or 0.0)


def delta_mean(before: dict, after: dict, histogram: str) -> float | None:
    """Mean of the observations a histogram took between the snapshots."""
    count = delta_sum(before, after, f"{histogram}_count")
    amount = delta_sum(before, after, f"{histogram}_sum")
    return amount / count if count and amount is not None else None
