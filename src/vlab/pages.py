"""Fills the README from saved raw results, so that no number in it is typed by hand.

A mark names the run and the value: <!-- vlab metal:point:short:base:0.5:ttft_s:p95 -->0,31<!-- /vlab -->.
A mark that starts a line takes a whole table, a mark inside a sentence takes one value.
"""

from __future__ import annotations

import argparse
import re
import statistics
from collections.abc import Iterable
from pathlib import Path

from vlab import report

MARK = re.compile(r"(<!-- vlab (\S+) -->)(.*?)(<!-- /vlab -->)", re.DOTALL)
UNITS = {"ttft_s": (2, 1), "ttft_from_send_s": (2, 1), "total_s": (2, 1), "tpot_s": (1, 1000)}


def _points(run: dict, name: str, config: str, level: str) -> list[dict]:
    return report.groups(run)[(name, config, float(level))]


def _middle(values: list[float | None], digits: int, scale: float = 1.0) -> str:
    present = [v * scale for v in values if v is not None]
    return report.number(statistics.median(present) if present else None, digits)


def point(run: dict, name: str, config: str, level: str, metric: str, q: str) -> str:
    digits, scale = UNITS[metric]
    return _middle([p["client"][metric][q] for p in _points(run, name, config, level)], digits, scale)


def share(run: dict, name: str, config: str, level: str) -> str:
    clients = [p["client"] for p in _points(run, name, config, level)]
    return f"{sum(c['in_limits'] for c in clients)} из {sum(c['judged'] for c in clients)}"


def sent(run: dict, name: str, config: str, level: str) -> str:
    """Different requests of the set that one repeat sent, warm-up included."""
    return _same(p["distinct_sent"] for p in _points(run, name, config, level))


def measured(run: dict, name: str, config: str, level: str) -> str:
    """Requests of one repeat that count, without the warm-up."""
    return _same(p["client"]["requests"] for p in _points(run, name, config, level))


def _same(counts: Iterable[int]) -> str:
    (count,) = set(counts)  # the schedule is one for every repeat
    return str(count)


def hidden(run: dict, name: str, config: str, level: str) -> str:
    clients = [p["client"] for p in _points(run, name, config, level)]
    return f"{sum(c['timing_hidden'] for c in clients)} из {sum(c['finished'] for c in clients)}"


def failed(run: dict, name: str, config: str, level: str) -> str:
    clients = [p["client"] for p in _points(run, name, config, level)]
    return f"{sum(c['errors'] for c in clients)} из {sum(c['requests'] for c in clients)}"


def waiting(run: dict, name: str, config: str, level: str) -> str:
    return _middle([p["engine"]["waiting_max"] for p in _points(run, name, config, level)], 0)


def hits(run: dict, name: str, config: str, level: str) -> str:
    return _middle([p["engine"]["prefix_hit_share"] for p in _points(run, name, config, level)], 0, 100)


def offered(run: dict, name: str, config: str, level: str) -> str:
    return report.number(_points(run, name, config, level)[0]["offered_per_s"])


def change(run: dict, name: str, config: str, level: str, metric: str) -> str:
    wanted = (name, config, float(level), metric)
    found = {(c["set"], c["config"], c["level"], c["metric"]): c["change"] for c in report.comparison(run)}
    return report.percent(found[wanted])


def capacity(run: dict, name: str) -> str:
    return report.number(run["calibration"]["sets"][name]["capacity_per_s"])


def load(run: dict) -> str:
    """The short form of the load table: what decides whether a level is kept."""
    rows = []
    for (name, config, level), points in report.groups(run).items():
        clients = [p["client"] for p in points]
        held = sum(not p["broken"] for p in points)
        rows.append(
            [
                name, config, report.number(level), offered(run, name, config, level),
                report.spread([p["completed_per_s"] for p in points]),
                report.spread([c["ttft_s"]["p95"] for c in clients]),
                report.spread([c["tpot_s"]["p95"] for c in clients], 1, 1000),
                report.spread([p["engine"]["waiting_max"] for p in points], 0),
                share(run, name, config, level), f"{held} из {len(points)}",
            ]
        )
    head = [
        "Набор", "Настройка", "Уровень", "Задано, запр./с", "Завершено, запр./с", "TTFT p95, с", "TPOT p95, мс",
        "В очереди, макс.", "Запросов в пределах", "Повторов в целях",
    ]
    return report.table(head, rows)


VALUES = {
    "point": point, "share": share, "sent": sent, "measured": measured, "hidden": hidden,
    "failed": failed,
    "waiting": waiting, "hits": hits, "offered": offered, "change": change,
    "capacity": capacity, "load": load, "limits": report.limits_table, "comparison": report.comparison_table,
    "crosscheck": report.crosscheck_text, "environment": report.environment_table, "selfcheck": report.selfcheck_line,
    "points": lambda run: str(len(run["points"])),
}


def fill(text: str, results: Path, folders: dict[str, Path] | None = None) -> str:
    runs: dict[str, dict] = {}

    def value(match: re.Match) -> str:
        opening, key, old, closing = match.groups()
        name, kind, *arguments = key.split(":")
        if name not in runs:
            runs[name] = report.load_run((folders or {}).get(name, results / name))
            report.check_proof(runs[name])
        new = VALUES[kind](runs[name], *arguments)
        return f"{opening}\n{new}\n{closing}" if old.startswith("\n") else f"{opening}{new}{closing}"

    return MARK.sub(value, text)


def stale(text: str, results: Path, folders: dict[str, Path] | None = None) -> list[str]:
    """Marks whose text differs from what the saved results give now."""
    fresh = fill(text, results, folders)
    pairs = zip(MARK.finditer(text), MARK.finditer(fresh), strict=True)
    return [old.group(2) for old, new in pairs if old.group(3) != new.group(3)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill the marked numbers and tables of a page from saved results.")
    parser.add_argument("page", type=Path, nargs="?", default=Path("README.md"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    text = args.page.read_text()
    changed = stale(text, args.results)
    args.page.write_text(fill(text, args.results))
    print(f"{args.page}: {len(MARK.findall(text))} marks, {len(changed)} changed")


if __name__ == "__main__":
    main()
