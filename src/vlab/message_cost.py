"""What one client message costs in model calls and tokens, counted from the first project's export."""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

REPLY_S, OUTSIDE_MODEL_S, TTFT_S = 30, 6, 2.0  # docs/plan.md, «Цели, выведенные из 30 секунд»


def _spread(values: list[int]) -> dict:
    return {"median": statistics.median(values), "max": max(values)}


def cost(rows: list[dict]) -> dict:
    messages: dict[tuple, list[dict]] = {}
    for row in rows:
        messages.setdefault((row["split"], row["scenario_id"], row["turn"]), []).append(row)
    calls = Counter(len(group) for group in messages.values())
    answer = max(row["max_tokens"] for row in rows)
    per_call_s = (REPLY_S - OUTSIDE_MODEL_S) / max(calls)
    return {
        "messages": len(messages),
        "calls": dict(sorted(calls.items())),
        "input_per_message": _spread([sum(r["tokens_in"] for r in g) for g in messages.values()]),
        "output_per_message": _spread([sum(r["tokens_out"] for r in g) for g in messages.values()]),
        "input_per_call": _spread([r["tokens_in"] for r in rows]),
        "output_per_call": _spread([r["tokens_out"] for r in rows]),
        "max_tokens": answer,
        "tpot_ms": (per_call_s - TTFT_S) / (answer - 1) * 1000,
    }


def table(found: dict) -> str:
    def cells(name: str) -> str:
        return f"{found[name]['median']:g} | {found[name]['max']}".replace(".", ",")

    calls = sum(number * count for number, count in found["calls"].items()) / found["messages"]
    return "\n".join([
        "| На одно сообщение клиента | Медиана | Максимум |",
        "|---|---|---|",
        f"| Вызовов модели (среднее {calls:.2f}) | 1 | {max(found['calls'])} |".replace(".", ","),
        f"| Токенов на входе | {cells('input_per_message')} |",
        f"| Токенов в ответе | {cells('output_per_message')} |",
    ])


if __name__ == "__main__":
    result = cost([json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()])
    print(table(result))
    print(json.dumps(result, ensure_ascii=False))
