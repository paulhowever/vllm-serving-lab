"""The engine side of a joint run, cut out of the samples that `vlab.serve` saved.

The other project sends the load, so a repeat is recognised by its number of finished calls.
"""

from __future__ import annotations

import gzip
import json
import sys
from datetime import datetime
from pathlib import Path

from vlab import report
from vlab.prom import delta_mean, delta_sum, parse, total

DONE = "vllm:request_success_total"
MEANS = {
    "queue_s": "vllm:request_queue_time_seconds", "ttft_s": "vllm:time_to_first_token_seconds",
    "tpot_s": "vllm:request_time_per_output_token_seconds", "e2e_s": "vllm:e2e_request_latency_seconds",
}


def repeats(samples: list[dict], warmup_calls: int, calls: int, count: int) -> list[dict]:
    seen = [(datetime.fromisoformat(s["at"]), parse(s["metrics"])) for s in samples if "metrics" in s]
    done = [total(values, DONE) or 0 for _, values in seen]
    if done[-1] != warmup_calls + calls * count:
        raise ValueError(f"the server finished {done[-1]:g} calls, expected {warmup_calls + calls * count}")
    found = []
    for number in range(count):
        low = warmup_calls + calls * number
        first = max(i for i, n in enumerate(done) if n <= low)
        last = min(i for i, n in enumerate(done) if n >= low + calls)
        (start, before), (end, after) = seen[first], seen[last]
        inside = [values for _, values in seen[first:last + 1]]
        queries, hits = (delta_sum(before, after, f"vllm:prefix_cache_{k}_total") for k in ("queries", "hits"))
        found.append({
            "from": f"{start:%H:%M:%S}", "to": f"{end:%H:%M:%S}",
            "calls_per_s": calls / (end - start).total_seconds(),
            "hit_share": hits / queries,
            "waiting_max": max(total(v, "vllm:num_requests_waiting") for v in inside),
            "running_max": max(total(v, "vllm:num_requests_running") for v in inside),
            **{key: delta_mean(before, after, name) for key, name in MEANS.items()},
        })
    return found


def summary(folder: Path, about: dict) -> list[dict]:
    text = gzip.decompress((folder / "metrics.jsonl.gz").read_bytes()).decode()
    samples = [json.loads(line) for line in text.splitlines()]
    found = repeats(samples, about["warmup_calls"], about["calls_per_repeat"], len(about["levels"]))
    return [{"level": level, **one} for level, one in zip(about["levels"], found, strict=True)]


def table(found: list[dict]) -> str:
    rows = []
    for level in sorted({one["level"] for one in found}):
        same = [one for one in found if one["level"] == level]

        def cell(key: str, digits: int = 2, scale: float = 1.0, same=same) -> str:
            return report.spread([one[key] for one in same], digits, scale)

        rows.append([
            report.number(level, 1), cell("calls_per_s"), cell("e2e_s"), cell("ttft_s"), cell("tpot_s", 1, 1000),
            cell("queue_s", 3), cell("running_max", 0), cell("waiting_max", 0), cell("hit_share", 1, 100),
        ])
    head = [
        "Разговоров в секунду", "Вызовов в секунду", "Весь вызов, с", "До первого токена, с", "На токен, мс",
        "Ожидание, с", "Активных, макс.", "В очереди, макс.", "Токенов из кэша, %",
    ]
    return report.table(head, rows)


def main() -> None:
    folder = Path(sys.argv[1])
    found = summary(folder / "joint-1", json.loads((folder / "joint.json").read_text()))
    lines = [f"- {report.number(one['level'], 1)} в секунду: {one['from']}–{one['to']} UTC" for one in found]
    text = "\n\n".join([
        "# Совместный прогон: сторона движка",
        "Файл собран командой `make report-joint` из `/metrics`, сохранённых раз в секунду. Времена — средние "
        "за повтор из гистограмм сервера. В ячейке медиана трёх повторов, в скобках наименьший и наибольший.",
        table(found), "## Повторы", "\n".join(lines),
    ])
    (folder / "report.md").write_text(text + "\n")
    print(f"{folder / 'report.md'}: {len(found)} repeats")


if __name__ == "__main__":
    main()
