"""Write the Grafana dashboard. Every expression uses metrics of vLLM 0.35.0 only."""

import json
from pathlib import Path

OUT = Path(__file__).parent / "grafana" / "dashboards" / "vllm.json"
SOURCE = {"type": "prometheus", "uid": "vlab-prometheus"}
RANGE = "[30s]"


def quantile(q: float, metric: str) -> str:
    return f"histogram_quantile({q}, sum by (le) (rate({metric}_bucket{RANGE})))"


def mean(metric: str) -> str:
    return f"sum(rate({metric}_sum{RANGE})) / sum(rate({metric}_count{RANGE}))"


PANELS = [
    ("Очередь: ждут и выполняются", "short", [
        ("ждут", "sum(vllm:num_requests_waiting)"), ("выполняются", "sum(vllm:num_requests_running)")]),
    ("TTFT", "s", [
        ("p50", quantile(0.5, "vllm:time_to_first_token_seconds")),
        ("p95", quantile(0.95, "vllm:time_to_first_token_seconds"))]),
    ("TPOT", "s", [
        ("p50", quantile(0.5, "vllm:request_time_per_output_token_seconds")),
        ("p95", quantile(0.95, "vllm:request_time_per_output_token_seconds"))]),
    ("Где запрос проводит время, среднее", "s", [
        ("очередь", mean("vllm:request_queue_time_seconds")),
        ("prefill", mean("vllm:request_prefill_time_seconds")),
        ("decode", mean("vllm:request_decode_time_seconds"))]),
    ("Токены в секунду", "short", [
        ("вход", f"sum(rate(vllm:prompt_tokens_total{RANGE}))"),
        ("выход", f"sum(rate(vllm:generation_tokens_total{RANGE}))")]),
    ("Заполнение KV-кэша", "percentunit", [("занято", "max(vllm:kv_cache_usage_perc)")]),
    ("Попадания в префиксный кэш", "percentunit", [
        ("доля токенов",
         f"sum(rate(vllm:prefix_cache_hits_total{RANGE})) / sum(rate(vllm:prefix_cache_queries_total{RANGE}))")]),
    ("Завершённые запросы и вытеснения в секунду", "short", [
        ("завершено", f"sum(rate(vllm:request_success_total{RANGE}))"),
        ("вытеснено", f"sum(rate(vllm:num_preemptions_total{RANGE}))")]),
]


def main() -> None:
    panels = []
    for index, (title, unit, queries) in enumerate(PANELS):
        targets = [
            {"refId": "ABC"[i], "datasource": SOURCE, "expr": expr, "legendFormat": name}
            for i, (name, expr) in enumerate(queries)
        ]
        panels.append(
            {
                "id": index + 1, "type": "timeseries", "title": title, "datasource": SOURCE, "targets": targets,
                "gridPos": {"h": 8, "w": 12, "x": 12 * (index % 2), "y": 8 * (index // 2)},
                "fieldConfig": {"defaults": {"unit": unit, "min": 0}, "overrides": []},
            }
        )
    board = {
        "uid": "vlab-vllm", "title": "vLLM: где начинается деградация", "schemaVersion": 42, "version": 1,
        "timezone": "browser", "refresh": "5s", "time": {"from": "now-15m", "to": "now"}, "panels": panels,
        "tags": ["vllm-serving-lab"],
    }
    OUT.write_text(json.dumps(board, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
