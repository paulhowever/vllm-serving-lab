"""Arrival schedules for the open loop: drawn before the run, saved, reused by every configuration."""

from __future__ import annotations

import json
import random
from pathlib import Path


def poisson_offsets(rate: float, duration_s: float, seed: int) -> list[float]:
    """Moments of a Poisson process with `rate` arrivals per second on [0, duration_s)."""
    rng = random.Random(seed)
    offsets = []
    moment = rng.expovariate(rate)
    while moment < duration_s:
        offsets.append(moment)
        moment += rng.expovariate(rate)
    return offsets


def exact_offsets(rate: float, warmup_s: float, measure_s: float, seed: int) -> list[float]:
    """Poisson arrivals given their number: round(rate * time) moments in the warm-up and in the window.

    One schedule serves every repeat, so a chance surplus or shortage of arrivals would never average out.
    With the number fixed, the moments of a Poisson process are independent and uniform.
    """
    rng = random.Random(seed)
    spans = ((0.0, warmup_s), (warmup_s, warmup_s + measure_s))
    return [m for a, b in spans for m in sorted(rng.uniform(a, b) for _ in range(round(rate * (b - a))))]


def save_schedule(path: Path, offsets: list[float], **meta) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**meta, "offsets_s": offsets}) + "\n")


def load_schedule(path: Path) -> dict:
    return json.loads(path.read_text())
