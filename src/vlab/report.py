"""Tables recounted from saved raw results. Nothing is measured here and no number is typed by hand."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import yaml

from vlab.analysis import queue_growth, sustainable_level, verdict
from vlab.engine_metrics import between, kv_cache_tokens, missing
from vlab.metrics import Limits, RequestRecord, summarize
from vlab.prom import parse
from vlab.runner import make_order, read_gz

NONE = "—"
MIN_CHANGE = 0.10  # smaller differences are not called differences, whatever the repeats say
BROKEN_NAMES = {
    "ttft": "TTFT", "tpot": "TPOT", "errors": "ошибки", "queue": "очередь растёт",
    "client": "клиент опоздал",
}
FIELD_NAMES = {
    "queue_s": "ожидание в очереди", "prefill_s": "prefill", "decode_s": "decode", "server_ttft_s": "TTFT сервера",
    "prefix_queries": "запрошено токенов в префиксном кэше", "prefix_hits": "найдено токенов в префиксном кэше",
    "preemptions": "вытеснения", "running": "активные запросы", "waiting": "очередь ожидания",
    "kv_usage": "заполнение KV-кэша",
}


COMPARISON_NOTE = (
    "«Больше разброса» значит: медианы отличаются хотя бы на 10 % и ни один повтор одной настройки не попал между "
    "повторами другой. Для двух одинаковых настроек по три повтора полное разделение случается само в 10 % сравнений, "
    "поэтому одно «да» — ещё не доказательство."
)


class RefusedError(RuntimeError):
    """The report would claim something the saved files do not prove."""


def _jsonl_gz(path: Path) -> list[dict]:
    return [json.loads(line) for line in read_gz(path).splitlines()]


def load_point(folder: Path, limits: Limits) -> dict:
    meta = json.loads((folder / "point.json").read_text())
    records = [RequestRecord.from_dict(r) for r in _jsonl_gz(folder / "records.jsonl.gz")]
    start, stop = meta["window_s"]
    samples = [s for s in _jsonl_gz(folder / "samples.jsonl.gz") if start <= s["t_s"] <= stop]
    before, after = (read_gz(folder / f"metrics_{side}.txt.gz") for side in ("before", "after"))
    client = summarize(records, limits)
    growth = queue_growth(samples, meta["offered_per_s"])

    def peak(key: str) -> float | None:
        return max((s[key] for s in samples if s.get(key) is not None), default=None)

    in_window = sum(not r.warmup for r in records)
    return {
        **meta, "scheduled_per_s": in_window / (stop - start),
        "distinct_sent": len({r.request_id.split("#")[0] for r in records}),  # "#" numbers the copies
        "client": client, "queue": growth, "broken": verdict(client, growth, limits),
        "peak_in_flight": peak("in_flight"),
        "engine": {
            **between(parse(before), parse(after)),
            "running_max": peak("running"), "waiting_max": peak("waiting"), "kv_usage_max": peak("kv_usage"),
            "kv_cache_tokens": kv_cache_tokens(before),
        },
        "missing": missing(after), "gpu": _gpu(folder / "gpu.csv"),
    }


def _gpu(path: Path) -> dict | None:
    if not path.exists():
        return None
    rows = [line.split(", ") for line in path.read_text().splitlines() if line.count(", ") == 4]
    numbers = [(float(r[0]), float(r[1])) for r in rows if r[0].replace(".", "").isdigit()]
    if not numbers:
        return None
    return {"utilization_mean": statistics.mean(n[0] for n in numbers), "memory_max_mib": max(n[1] for n in numbers)}


def load_run(folder: Path) -> dict:
    if not (folder / "plan.yaml").exists():
        raise RefusedError(f"{folder}: нет сохранённого прогона, отчёт строить не из чего")
    plan = yaml.safe_load((folder / "plan.yaml").read_text())
    limits = Limits(**plan["limits"])
    environment = folder / "environment.json"
    state, crosscheck = folder / "run.json", folder / "crosscheck.json"
    return {
        "plan": plan,
        "environment": json.loads(environment.read_text()) if environment.exists() else None,
        "selfcheck": json.loads((folder / "selfcheck.json").read_text()),
        "calibration": json.loads((folder / "calibration.json").read_text()),
        "state": json.loads(state.read_text()) if state.exists() else {"done": [], "not_done": []},
        "crosscheck": json.loads(crosscheck.read_text()) if crosscheck.exists() else None,
        "points": [load_point(p.parent, limits) for p in sorted(folder.glob("points/*/point.json"))],
    }


def left_out(run: dict) -> list[dict]:
    """Planned points without a result. Counted from the plan and the files, so a crash cannot hide any."""
    measured = {p["id"] for p in run["points"]}
    reasons = {n["id"]: n["reason"] for n in run["state"]["not_done"]}
    return [
        {"id": p["id"], "reason": reasons.get(p["id"], "прогон прерван")}
        for p in make_order(run["plan"]) if p["id"] not in measured
    ]


def title(run: dict) -> str:
    """The platform as the environment record names it, not as the plan hoped."""
    env = run["environment"]
    if env["platform"] == "nvidia":
        return f"vLLM на {env['gpu'].split(',')[0].strip()}"
    return f"{env['chip']}, Metal" if env["platform"] == "metal" else run["plan"]["label"]


def check_proof(run: dict) -> None:
    """A page may name a platform only when the environment record proves it."""
    platform, env = run["plan"]["platform"], run["environment"]
    if env is None:
        raise RefusedError("no environment.json: unknown what the numbers were measured on")
    if env["platform"] != platform:
        raise RefusedError(f"the environment was recorded on {env['platform']}, the plan says {platform}")
    if platform == "nvidia" and "NVIDIA-SMI" not in (env.get("nvidia_smi") or ""):
        raise RefusedError("no nvidia-smi output in environment.json: this is not an NVIDIA result")
    if platform == "metal" and not (env.get("chip") or "").startswith("Apple"):
        raise RefusedError(f"the chip is {env.get('chip')}, not an Apple one")
    engine = env["engine"]
    if platform != "mock" and (
        engine["name"] != "vllm" or not engine.get("version") or engine.get("served_model") != run["plan"]["model"]
    ):
        raise RefusedError(f"the engine that answered is {engine}, this page needs vLLM with {run['plan']['model']}")
    if platform == "nvidia" and not env.get("gpu"):
        raise RefusedError("nvidia-smi did not name the card")


# --- formatting -----------------------------------------------------------------------------------

def number(value: float | None, digits: int = 2) -> str:
    # Adding 0.0 turns the "-0.0" of a rounded tiny negative into a plain zero.
    return NONE if value is None else f"{round(value, digits) + 0.0:.{digits}f}".replace(".", ",").replace("-", "−")


def spread(values: list[float | None], digits: int = 2, scale: float = 1.0) -> str:
    """Median of the repeats and their range."""
    present = [v * scale for v in values if v is not None]
    if not present:
        return NONE
    middle = number(statistics.median(present), digits)
    if len(present) == 1:
        return middle
    return f"{middle} [{number(min(present), digits)}–{number(max(present), digits)}]"


def percent(change: float) -> str:
    rounded = round(change * 100)
    return "0 %" if rounded == 0 else f"{rounded:+d} %".replace("-", "−")


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def groups(run: dict) -> dict[tuple[str, str, float], list[dict]]:
    found: dict[tuple[str, str, float], list[dict]] = {}
    for point in run["points"]:
        found.setdefault((point["set"], point["config"], point["level"]), []).append(point)
    return {key: sorted(found[key], key=lambda p: p["repeat"]) for key in sorted(found)}


def load_table(run: dict) -> str:
    rows = []
    for (name, config, level), points in groups(run).items():
        clients = [p["client"] for p in points]
        good, judged = sum(c["in_limits"] for c in clients), sum(c["judged"] for c in clients)
        finished = sum(c["finished"] for c in clients)
        errors = sum(c["errors"] for c in clients)
        broken = sorted({b for p in points for b in p["broken"]})
        held = sum(not p["broken"] for p in points)
        rows.append(
            [
                name, config, number(level), number(points[0]["offered_per_s"]), number(points[0]["scheduled_per_s"]),
                spread([p["completed_per_s"] for p in points]), spread([p["peak_in_flight"] for p in points], 0),
                spread([c["ttft_s"]["p50"] for c in clients]), spread([c["ttft_s"]["p95"] for c in clients]),
                spread([c["tpot_s"]["p95"] for c in clients], 1, 1000), spread([c["total_s"]["p95"] for c in clients]),
                spread([c["output_tokens_per_s"] for c in clients], 0), f"{good} из {judged}",
                f"{errors} из {finished}",
                spread([c["send_lag_s"]["p95"] for c in clients], 1, 1000),
                f"да, {held} из {len(points)}" if not broken
                else f"{held} из {len(points)}: " + ", ".join(BROKEN_NAMES[b] for b in broken),
            ]
        )
    head = [
        "Набор", "Настройка", "Уровень", "Задано, запр./с", "По расписанию, запр./с", "Завершено, запр./с",
        "В работе, макс.", "TTFT p50, с", "TTFT p95, с",
        "TPOT p95, мс", "Всё время p95, с", "Выход, ток./с", "В пределах", "Ошибки",
        "Опоздание отправки p95, мс", "Повторы в целях",
    ]
    return table(head, rows)


def hidden_note(run: dict) -> str | None:
    """Which answers have no TTFT and TPOT, because the server did not show when they began."""
    found = []
    for (name, config, level), points in groups(run).items():
        hidden = sum(p["client"]["timing_hidden"] for p in points)
        if hidden:
            finished = sum(p["client"]["finished"] for p in points)
            found.append(f"- `{name}`, `{config}`, уровень {number(level)}: {hidden} из {finished}")
    if not found:
        return None
    return (
        "**Ответы с вызовом инструмента посчитаны отдельно.** Пока vLLM разбирает начало вызова, он ничего не шлёт, и "
        "когда пришёл первый токен, клиенту неизвестно. TTFT, TPOT, «В пределах» и «Повторы в целях» посчитаны без "
        "таких ответов, «Всё время» и «Выход» — вместе с ними. Не вошли:\n\n" + "\n".join(found)
    )


def engine_table(run: dict) -> str:
    rows = []
    for (name, config, level), points in groups(run).items():
        engines = [p["engine"] for p in points]
        gpus = [p["gpu"] or {} for p in points]
        rows.append(
            [
                name, config, number(level),
                *(spread([e[key] for e in engines]) for key in ("queue_s", "prefill_s", "decode_s")),
                *(spread([e[key] for e in engines], 0) for key in ("running_max", "waiting_max")),
                spread([p["queue"]["slope_per_s"] for p in points]),
                spread([p["queue"]["in_flight_slope_per_s"] for p in points]),
                spread([e["kv_cache_tokens"] for e in engines], 0),
                spread([e["kv_usage_max"] for e in engines], 1, 100),
                spread([e["prefix_hit_share"] for e in engines], 1, 100),
                spread([g.get("utilization_mean") for g in gpus], 0),
                spread([g.get("memory_max_mib") for g in gpus], 0),
            ]
        )
    head = [
        "Набор", "Настройка", "Уровень", "Ожидание, с", "Prefill, с", "Decode, с", "Активных, макс.",
        "В очереди, макс.", "Рост очереди, запр./с",
        "Рост числа запросов в работе, запр./с", "KV-кэш, токенов", "KV-кэш занят, макс. %", "Попадания в префикс, %",
        "GPU, %", "Память GPU, МиБ",
    ]
    return table(head, rows)


def limits_found(run: dict) -> list[dict]:
    """The highest sustainable rate of every set and configuration of the plan."""
    planned: dict[tuple[str, str], dict[float, int]] = {}
    for p in make_order(run["plan"]):
        levels = planned.setdefault((p["set"], p["config"]), {})
        levels[p["level"]] = levels.get(p["level"], 0) + 1
    measured = groups(run)
    found = []
    for (name, config), levels in sorted(planned.items()):
        rows = {level: measured.get((name, config, level), []) for level in levels}
        rates = {level: points[0]["offered_per_s"] for level, points in rows.items() if points}
        best, stopped, at = sustainable_level({k: [p["broken"] for p in v] for k, v in rows.items()}, levels)
        found.append(
            {
                "set": name, "config": config, "sustainable_per_s": rates.get(best), "stopped": stopped,
                "stopped_level": at, "repeats": len(rows[at]) if at else None,
                "repeats_planned": levels[at] if at else None, "measured_per_s": sorted(rates.values()),
            }
        )
    return found


def limits_table(run: dict) -> str:
    rows = []
    for found in limits_found(run):
        best, measured = found["sustainable_per_s"], found["measured_per_s"]
        text = number(best)
        if found["stopped"] == "incomplete":
            text = NONE if best is None else f"не меньше {text}"
            text += f" (на уровне {number(found['stopped_level'])} повторов {found['repeats']} "
            text += f"из {found['repeats_planned']})"
        elif best is None:
            text = f"меньше {number(measured[0])}, ниже не измеряли"
        elif found["stopped"] is None:
            text = f"не меньше {text}, выше не измеряли"
        rows.append([found["set"], found["config"], text, "; ".join(number(r) for r in measured)])
    return table(["Набор", "Настройка", "Держит, запр./с", "Измеренные уровни, запр./с"], rows)


def comparison(run: dict) -> list[dict]:
    """Every other configuration against the calibration one at equal load."""
    base = run["plan"]["calibration"]["config"]
    found = []
    by_key = groups(run)
    for (name, config, level), points in by_key.items():
        reference = by_key.get((name, base, level))
        if config == base or not reference:
            continue
        for metric in ("ttft_s", "tpot_s"):
            a = [p["client"][metric]["p95"] for p in reference]
            b = [p["client"][metric]["p95"] for p in points]
            if None in a or None in b:
                continue
            found.append(
                {
                    "set": name, "level": level, "config": config, "metric": metric, "base": a, "other": b,
                    "change": statistics.median(b) / statistics.median(a) - 1,
                    # Repeats of the two settings do not overlap at all.
                    "beyond_spread": abs(statistics.median(b) / statistics.median(a) - 1) >= MIN_CHANGE
                    and len(a) > 1 and len(b) > 1 and (max(a) < min(b) or max(b) < min(a)),
                }
            )
    return found


def comparison_table(run: dict) -> str:
    rows = []
    for c in comparison(run):
        digits, scale, unit = (2, 1, "с") if c["metric"] == "ttft_s" else (1, 1000, "мс")
        rows.append(
            [
                c["set"], number(c["level"]), c["config"], f"{c['metric'][:4].upper()} p95, {unit}",
                spread(c["base"], digits, scale), spread(c["other"], digits, scale),
                percent(c["change"]), "да" if c["beyond_spread"] else "нет",
            ]
        )
    head = ["Набор", "Уровень", "Настройка", "Показатель", "Базовая", "Другая", "Изменение", "Больше разброса"]
    return table(head, rows)


def environment_table(run: dict) -> str:
    env = run["environment"]
    engine = env["engine"]
    rows = [["Движок", f"{engine['name']} {engine.get('version') or ''}".strip()]]
    if run["plan"]["platform"] != "mock":
        rows.append(["Модель", f"`{env['model']}`, ревизия `{env['revision']}`"])
    if env.get("gpu"):
        rows.append(["GPU, память, драйвер, compute capability", env["gpu"].replace("\n", "; ")])
    if env.get("chip"):
        rows.append(["Процессор и общая память", f"{env['chip']}, {env['memory_bytes'] / 2**30:.0f} ГБ"])
    rows += [["Система", env["os"]], ["Python клиента", env["python"]], ["Записано", env["recorded_at"]]]
    rows += [[name, text.replace("\n", "; ")] for name, text in env["commands"].items() if text]
    return table(["Что", "Значение"], rows)


def selfcheck_line(run: dict) -> str:
    last = run["selfcheck"]["tried"][-1]
    return (
        f"При {number(last['rate_per_s'], 0)} запр./с ({last['requests']} запросов, {last['events']} событий, до "
        f"{last['peak_in_flight']} одновременно) клиент вместе с заглушкой добавил к TTFT "
        f"{number(last['ttft_excess_ms']['p95'], 1)} мс по p95 при пределе {number(last['limit_ms'], 0)} мс. "
        f"Частоты до {number(run['selfcheck']['verified_rate_per_s'], 0)} запр./с разрешены. Опоздание отправки в "
        "самих точках стоит в таблице нагрузки: если его p95 больше 20 мс, точка не засчитана."
    )


def crosscheck_text(run: dict) -> str:
    found = run["crosscheck"]
    if "failed" in found:
        return f"Сверка не удалась: {found['failed']}."
    rows = [
        [name, q, number(pair["vlab"], 1), number(pair["bench"], 1), percent(pair["vlab"] / pair["bench"] - 1)]
        for name, values in found["metrics"].items() for q, pair in values.items()
    ]
    done = found["completed"]
    return (
        f"Одни и те же {found['requests']} запросов при {number(found['rate_per_s'])} запр./с. Завершено: этот клиент "
        f"{done['vlab']}, `vllm bench serve` {done['bench']}. Моменты прибытия каждый инструмент выбирает сам, поэтому "
        "сравниваются распределения, а не отдельные запросы. TTFT здесь у обоих от фактической отправки.\n\n"
        + table(["Показатель", "Перцентиль", "Этот клиент", "`vllm bench serve`", "Разница"], rows)
    )


def missing_fields(run: dict) -> dict[str, str]:
    found: dict[str, str] = {}
    for point in run["points"]:
        found |= point["missing"]
    return found


def render(run: dict) -> str:
    check_proof(run)
    plan = run["plan"]
    limits = plan["limits"]
    absent = missing_fields(run)
    parts = [
        f"# Результаты: {title(run)}",
        "Файл собран командой из сохранённых записей, руками не правится.",
        "## На чём измерено", environment_table(run),
        "## Клиент", selfcheck_line(run),
        "## Предельная нагрузка",
        f"Цели: p95 TTFT ≤ {number(limits['ttft_s'], 1)} с, p95 TPOT ≤ {number(limits['tpot_s'] * 1000, 0)} мс, "
        f"ошибок ≤ {number(limits['error_share'] * 100, 0)} %, очередь не растёт. Уровень засчитан, если в целях все "
        "повторы, заданные планом, и все уровни ниже.",
        limits_table(run),
        "## Нагрузка и задержка",
        "Медиана повторов, в скобках наименьшее и наибольшее. Время считается от запланированного момента запроса. "
        "Моменты прибытия случайные, их число в окне задано частотой. Расписание одно для всех настроек и повторов.",
        load_table(run), *filter(None, [hidden_note(run)]),
        "## Что происходило на сервере",
        "Средние времена взяты из гистограмм `/metrics` за всю точку вместе с прогревом. Размер KV-кэша движок "
        "выбирает при каждом запуске по свободной памяти, поэтому он может отличаться между повторами.",
        engine_table(run),
    ]
    if comparison(run):
        parts += ["## Сравнение настроек при равной нагрузке", COMPARISON_NOTE, comparison_table(run)]
    if run["crosscheck"]:
        parts += ["## Сверка с `vllm bench serve`", crosscheck_text(run)]
    parts.append("## Чего сервер не отдаёт")
    fields = [f"- {FIELD_NAMES[key]}: нет метрики `{name}`" for key, name in sorted(absent.items())]
    if not any(p["gpu"] for p in run["points"]):
        fields.append("- загрузка и память GPU: нет `nvidia-smi`")
    parts.append("\n".join(fields) or "Все запланированные поля есть.")
    parts.append("## Что не сделано")
    left = left_out(run)
    parts.append("\n".join(f"- `{n['id']}`: {n['reason']}" for n in left) or "Все точки плана измерены.")
    return "\n\n".join(parts) + "\n"


def summary(run: dict) -> dict:
    """The numbers of the page for other programs: the README and the tests read this file."""
    return {
        "platform": run["plan"]["platform"], "label": title(run), "not_done": left_out(run),
        "limits": run["plan"]["limits"],
        "selfcheck": run["selfcheck"]["tried"][-1], "sustainable": limits_found(run),
        "comparison": comparison(run), "crosscheck": run["crosscheck"],
        "missing": missing_fields(run), "points": run["points"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild report.md and summary.json from saved raw results.")
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        run = load_run(args.run)
        text = render(run)
    except RefusedError as refusal:
        sys.exit(f"Отчёт не построен. {refusal}")
    (args.run / "report.md").write_text(text)
    (args.run / "summary.json").write_text(json.dumps(summary(run), indent=1, ensure_ascii=False) + "\n")
    print(f"{args.run / 'report.md'}: {len(run['points'])} points")


if __name__ == "__main__":
    main()
