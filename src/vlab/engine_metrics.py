"""Server-side numbers of the measurement plan and the names vLLM 0.35.0 gives them.

What a server does not export stays None and is listed as missing, never replaced by a guess.
"""

from __future__ import annotations

import re

from vlab.prom import delta_mean, delta_sum, metric_names

HISTOGRAMS = {
    "queue_s": "vllm:request_queue_time_seconds",
    "prefill_s": "vllm:request_prefill_time_seconds",
    "decode_s": "vllm:request_decode_time_seconds",
    "server_ttft_s": "vllm:time_to_first_token_seconds",
}
COUNTERS = {
    "prefix_queries": "vllm:prefix_cache_queries_total",
    "prefix_hits": "vllm:prefix_cache_hits_total",
    "preemptions": "vllm:num_preemptions_total",
}
GAUGE_NAMES = {
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "kv_usage": "vllm:kv_cache_usage_perc",
}
PLANNED = {
    **{key: f"{name}_sum" for key, name in HISTOGRAMS.items()}, **COUNTERS, **GAUGE_NAMES,
}


def missing(text: str) -> dict[str, str]:
    """Planned fields the server does not export: field -> metric name."""
    present = metric_names(text)
    return {key: name for key, name in PLANNED.items() if name not in present}


def kv_cache_tokens(text: str) -> int | None:
    """The KV cache the engine really got at this start: on a busy Mac it is smaller than asked for."""
    found = re.search(r'^vllm:cache_config_info\{.*?kv_cache_size_tokens="(\d+)"', text, re.M)
    return int(found[1]) if found else None


def between(before: dict, after: dict) -> dict:
    """Means and sums over everything the server did between two snapshots, warm-up included."""
    found = {key: delta_mean(before, after, name) for key, name in HISTOGRAMS.items()}
    found |= {key: delta_sum(before, after, name) for key, name in COUNTERS.items()}
    queries, hits = found["prefix_queries"], found["prefix_hits"]
    found["prefix_hit_share"] = hits / queries if queries and hits is not None else None
    return found
