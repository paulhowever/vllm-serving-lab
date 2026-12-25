"""One picture: the same server and requests below its capacity and above it.

Every dot is a saved request, every step of the queue a saved sample of `/metrics`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from vlab.report import load_run, number, title
from vlab.runner import read_gz

INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = ("#257de0", "#f47230")


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in read_gz(path).splitlines()]


def draw(folder: Path, name: str, config: str, repeat: int, out: Path) -> None:
    run = load_run(folder)
    points = sorted(
        (p for p in run["points"] if (p["set"], p["config"], p["repeat"]) == (name, config, repeat)),
        key=lambda p: p["level"],
    )
    points = [points[0], points[-1]]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "svg.hashsalt": "vlab"})
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, layout="constrained")
    for point, color in zip(points, COLORS, strict=True):
        saved = folder / "points" / point["id"]
        label = f"{number(point['level'])} ёмкости, {number(point['offered_per_s'])} запр./с"
        records = _rows(saved / "records.jsonl.gz")
        schedule = json.loads((folder / "schedules" / f"{name}-{point['level']:g}.json").read_text())
        origin = min(r["scheduled_s"] for r in records) - schedule["offsets_s"][0]
        answered = [r for r in records if r["first_token_s"] is not None]
        top.scatter(
            [r["scheduled_s"] - origin for r in answered], [r["first_token_s"] - r["scheduled_s"] for r in answered],
            s=42, color=color, edgecolors="white", linewidths=1, label=label, zorder=3,
        )
        samples = [s for s in _rows(saved / "samples.jsonl.gz") if s.get("waiting") is not None]
        bottom.step([s["t_s"] for s in samples], [s["waiting"] for s in samples], where="post", color=color,
                    linewidth=2, label=label, zorder=3)
    limit, start = run["plan"]["limits"]["ttft_s"], points[0]["window_s"][0]
    top.axhline(limit, color=SOFT, linewidth=1.5, dashes=(4, 2.7), zorder=2)
    top.annotate(f"цель {number(limit, 0)} с", (1, limit), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                 textcoords="offset points", ha="right", color=SOFT)
    top.set_title("Время до первого токена от запланированного момента, с", loc="left", fontsize=11, color=INK)
    bottom.set_title("Запросов в очереди сервера", loc="left", fontsize=11, color=INK)
    bottom.set_xlabel(f"Время от начала точки, с (до {number(start, 0)} с прогрев)", color=SOFT)
    for axis in (top, bottom):
        axis.set_ylim(bottom=0)
        axis.yaxis.set_major_locator(MaxNLocator(5, integer=axis is bottom))
        axis.yaxis.set_major_formatter(lambda value, _: f"{value:g}".replace(".", ","))
        axis.xaxis.set_major_formatter(lambda value, _: f"{value:g}".replace(".", ","))
        axis.grid(axis="y", color=GRID, linewidth=1)
        axis.tick_params(colors=SOFT, length=0)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color(AXIS)
    handles, labels = top.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower left", ncols=2, frameon=False, labelcolor=INK)
    figure.suptitle(f"{title(run)}: набор {name}, настройка {config}", x=0.01, ha="left", color=INK)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, facecolor="white", metadata={"Date": None})
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw one repeat of a set on its lowest and highest level.")
    parser.add_argument("run", type=Path)
    parser.add_argument("--set", default="short")
    parser.add_argument("--config", default="base")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.run / "overload.svg"
    draw(args.run, args.set, args.config, args.repeat, out)
    print(out)


if __name__ == "__main__":
    main()
