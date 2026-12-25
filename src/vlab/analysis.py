"""Rules of the measurement plan: is the queue growing, is a level sustainable."""

from __future__ import annotations

from vlab.metrics import Limits

CLIENT_LAG_S = 0.020  # p95: a client that sends later than this measures itself, not the server
GROWTH_SHARE = 0.05  # of the offered rate: this many requests per second the server fails to take


def slope(points: list[tuple[float, float]]) -> float | None:
    """Least squares slope of y over x."""
    if len(points) < 3:
        return None
    mean_x = sum(x for x, _ in points) / len(points)
    mean_y = sum(y for _, y in points) / len(points)
    spread = sum((x - mean_x) ** 2 for x, _ in points)
    return sum((x - mean_x) * (y - mean_y) for x, y in points) / spread if spread else None


def queue_growth(samples: list[dict], offered_per_s: float) -> dict:
    """The engine's waiting gauge; without it, requests in flight at the client, named as such."""
    points = [(s["t_s"], s["waiting"]) for s in samples if s.get("waiting") is not None]
    source = "vllm:num_requests_waiting"
    if len(points) < 3:
        points = [(s["t_s"], s["in_flight"]) for s in samples]
        source = "client_in_flight"
    found = slope(points)
    held = slope([(s["t_s"], s["in_flight"]) for s in samples if s.get("in_flight") is not None])
    return {
        "source": source,
        "slope_per_s": found,
        # Shown, not judged: with few requests its own noise is above the threshold.
        "in_flight_slope_per_s": held,
        "threshold_per_s": GROWTH_SHARE * offered_per_s,
        "growing": found is not None and found >= GROWTH_SHARE * offered_per_s,
        "max": max((y for _, y in points), default=None),
    }


def verdict(summary: dict, growth: dict, limits: Limits) -> list[str]:
    """Broken targets of one run. An empty list means the run is within them all."""

    def above(value: float | None, limit: float) -> bool:
        return value is None or value > limit

    broken = []
    if above(summary["ttft_s"]["p95"], limits.ttft_s):
        broken.append("ttft")
    if above(summary["tpot_s"]["p95"], limits.tpot_s):
        broken.append("tpot")
    if above(summary["error_share"], limits.error_share):
        broken.append("errors")
    if growth["growing"]:
        broken.append("queue")
    if (summary.get("send_lag_s", {}).get("p95") or 0.0) > CLIENT_LAG_S:
        broken.append("client")
    return broken


def sustainable_level(
    levels: dict[float, list[list[str]]], planned: dict[float, int]
) -> tuple[float | None, str | None, float | None]:
    """The highest planned level that is kept in every planned repeat, together with every lower level.

    Also why the search stopped, "broken" or "incomplete", and on which level.
    """
    best = None
    for level in sorted(planned):
        runs = levels.get(level, [])
        if any(runs):
            return best, "broken", level
        if len(runs) < planned[level]:
            return best, "incomplete", level
        best = level
    return best, None, None
