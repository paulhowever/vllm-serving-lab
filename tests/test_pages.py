"""The README holds no number of its own: every one is filled in from saved raw results."""

import json
import re
from pathlib import Path

import pytest

from vlab.pages import fill, stale
from vlab.report import load_run, render, summary
from vlab.runner import read_gz

ROOT = Path(__file__).parent.parent
SAVED = sorted(p.parent for p in ROOT.glob("results/*/run.json"))


def test_numbers_and_tables_are_filled_from_the_run(run_dir):
    text = (
        "TTFT <!-- vlab run:point:short:base:0.5:ttft_s:p95 -->?<!-- /vlab --> с\n"
        "<!-- vlab run:limits -->\nold\n<!-- /vlab -->\n"
    )
    done = fill(text, run_dir.parent, {"run": run_dir})
    point = next(p for p in load_run(run_dir)["points"] if p["level"] == 0.5)
    expected = f"{point['client']['ttft_s']['p95']:.2f}".replace(".", ",")
    assert f"-->{expected}<!--" in done
    assert "| Набор | Настройка |" in done and "old" not in done
    assert fill(done, run_dir.parent, {"run": run_dir}) == done


def test_a_changed_number_is_caught(run_dir):
    good = fill("<!-- vlab run:capacity:short -->?<!-- /vlab -->", run_dir.parent, {"run": run_dir})
    assert stale(good, run_dir.parent, {"run": run_dir}) == []
    assert stale(good.replace("-->2", "-->9"), run_dir.parent, {"run": run_dir}) == ["run:capacity:short"]


def test_an_unknown_mark_is_an_error(run_dir):
    with pytest.raises(KeyError):
        fill("<!-- vlab run:nonsense -->?<!-- /vlab -->", run_dir.parent, {"run": run_dir})


@pytest.mark.parametrize("page", ["README.md", "STATUS.md"])
def test_page_agrees_with_the_saved_results(page):
    text = (ROOT / page).read_text()
    assert "<!-- vlab " in text
    assert stale(text, ROOT / "results") == []


@pytest.mark.parametrize("folder", SAVED, ids=lambda p: p.name)
def test_saved_reports_agree_with_their_raw_records(folder):
    run = load_run(folder)
    assert (folder / "report.md").read_text() == render(run)
    assert json.loads((folder / "summary.json").read_text()) == json.loads(json.dumps(summary(run)))


def test_a_report_says_which_answers_were_not_timed():
    agent, export = (render(load_run(ROOT / "results" / name)) for name in ("metal-agent-3b", "metal-export-3b"))
    assert "`dialog_replay`, `base`, уровень 0,50: 18 из 69" in agent
    assert "вызовом инструмента" not in export  # nothing was hidden there


def test_a_page_counts_the_requests_a_level_really_sent():
    text = "".join(
        f"<!-- vlab {run}:{kind}:dialog_replay:base:{level} -->?<!-- /vlab -->;"
        for run in ("metal-agent-3b", "metal-export-3b") for level in (0.5, 1.25) for kind in ("sent", "measured")
    )
    done = re.findall(r"-->(\d+)<!--", fill(text, ROOT / "results"))
    assert done == ["26", "23", "38", "58", "138", "123", "342", "307"]


def test_no_saved_file_names_a_home_folder():
    saved = [p for p in ROOT.glob("results/**/*") if p.is_file() and "logs" not in p.parts and p.name != "bench.log"]
    texts = {p: read_gz(p) if p.suffix == ".gz" else p.read_text() for p in [*saved, *ROOT.glob("tests/data/*")]}
    assert [str(p) for p, text in texts.items() if re.search(r"/(Users|home)/\w", text)] == []


def test_a_page_counts_the_requests_that_failed():
    text = "".join(
        f"<!-- vlab nvidia-t4:failed:long_shared:{config}:0.75 -->?<!-- /vlab -->;" for config in ("base", "cache_off")
    )
    assert re.findall(r"-->(\d+ из \d+)<!--", fill(text, ROOT / "results")) == ["0 из 360", "240 из 360"]
