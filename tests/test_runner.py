"""The whole chain against the stub whose capacity is known in advance."""

import json
import shutil
from pathlib import Path

import pytest
import yaml
from conftest import PLAN, small

from vlab.engine_metrics import kv_cache_tokens
from vlab.report import RefusedError, load_run, render
from vlab.runner import choose_engine, dry, make_order, run_plan, server_arguments

ROOT = Path(__file__).parent.parent

def test_the_known_capacity_is_found(run_dir):
    calibration = json.loads((run_dir / "calibration.json").read_text())
    assert calibration["sets"]["short"]["capacity_per_s"] == pytest.approx(4 / 0.177, rel=0.12)


def test_overload_is_seen_as_a_growing_queue(run_dir):
    run = load_run(run_dir)
    by_level = {p["level"]: p for p in run["points"]}
    assert by_level[0.5]["broken"] == []
    assert "queue" in by_level[1.4]["broken"]
    assert by_level[1.4]["completed_per_s"] == pytest.approx(4 / 0.177, rel=0.12)
    assert by_level[1.4]["offered_per_s"] > by_level[1.4]["completed_per_s"]


def test_everything_needed_for_a_recount_is_saved(run_dir):
    for name in ("environment.json", "plan.yaml", "selfcheck.json", "calibration.json", "run.json", "order.json"):
        assert (run_dir / name).exists(), name
    point = next((run_dir / "points").iterdir())
    assert {p.name for p in point.iterdir()} >= {
        "point.json", "records.jsonl.gz", "samples.jsonl.gz", "metrics_before.txt.gz", "metrics_after.txt.gz",
    }
    assert list((run_dir / "schedules").glob("*.json"))


def test_a_finished_run_is_not_measured_twice(run_dir):
    before = {p: p.stat().st_mtime_ns for p in run_dir.rglob("records.jsonl.gz")}
    run_plan(small(), run_dir)
    assert {p: p.stat().st_mtime_ns for p in run_dir.rglob("records.jsonl.gz")} == before


def test_time_spent_before_the_runner_counts(tmp_path):
    run_plan(small(budget_s=100), tmp_path, spent_s=1000)
    assert json.loads((tmp_path / "run.json").read_text())["done"] == []


def test_the_budget_stops_between_points_and_names_what_is_left(tmp_path):
    run_plan(small(budget_s=0), tmp_path)
    state = json.loads((tmp_path / "run.json").read_text())
    assert state["done"] == []
    assert len(state["not_done"]) == 2
    assert {n["reason"] for n in state["not_done"]} == {"time budget"}


def test_order_is_seeded_shuffled_and_goes_by_repeats():
    order = make_order(PLAN)
    assert order == make_order(PLAN)
    assert order != make_order({**PLAN, "seed": 1})
    assert [p["repeat"] for p in order] == sorted(p["repeat"] for p in order)
    assert len({p["id"] for p in order}) == len(order) == 2 * 2 * 2 + 1


def test_report_names_the_platform(run_dir):
    text = render(load_run(run_dir))
    assert "SSE-заглушка, модели нет" in text
    assert "NVIDIA" not in text


def test_report_shows_both_clients_side_by_side(run_dir, tmp_path):
    out = tmp_path / "checked"
    shutil.copytree(run_dir, out)
    assert "vllm bench serve" not in render(load_run(out))
    both = {"p50": {"vlab": 100.0, "bench": 104.0}, "p95": {"vlab": 200.0, "bench": 190.0}}
    found = {"rate_per_s": 2.0, "requests": 40, "completed": {"vlab": 40, "bench": 40}, "metrics": {"TPOT, мс": both}}
    (out / "crosscheck.json").write_text(json.dumps(found))
    text = render(load_run(out))
    assert "| TPOT, мс | p50 | 100,0 | 104,0 | −4 % |" in text
    (out / "crosscheck.json").write_text(json.dumps({"failed": "vllm bench serve ended with code 1"}))
    assert "Сверка не удалась: vllm bench serve ended with code 1" in render(load_run(out))


def nvidia_copy(run_dir, tmp_path, smi):
    out = tmp_path / "fake"
    shutil.copytree(run_dir, out)
    plan = yaml.safe_load((out / "plan.yaml").read_text())
    (out / "plan.yaml").write_text(yaml.safe_dump({**plan, "platform": "nvidia", "label": "NVIDIA T4"}))
    env = json.loads((out / "environment.json").read_text())
    (out / "environment.json").write_text(json.dumps({**env, "platform": "nvidia", "nvidia_smi": smi}))
    return out


@pytest.mark.parametrize("smi", [None, "", "command not found"])
def test_nvidia_report_is_refused_without_nvidia_smi(run_dir, tmp_path, smi):
    with pytest.raises(RefusedError, match="nvidia-smi"):
        render(load_run(nvidia_copy(run_dir, tmp_path, smi)))


def test_nvidia_report_is_refused_without_an_environment_file(run_dir, tmp_path):
    out = nvidia_copy(run_dir, tmp_path, "x")
    (out / "environment.json").unlink()
    with pytest.raises(RefusedError, match="environment"):
        render(load_run(out))


def test_results_of_a_stub_cannot_be_relabelled_as_nvidia(run_dir, tmp_path):
    """Real nvidia-smi text is not enough: the environment names the engine that answered."""
    out = nvidia_copy(run_dir, tmp_path, "| NVIDIA-SMI 580.95.05   Driver Version: 580.95.05 |")
    with pytest.raises(RefusedError, match="engine"):
        render(load_run(out))


METAL = yaml.safe_load((ROOT / "plans" / "metal.yaml").read_text())
T4 = yaml.safe_load((ROOT / "plans" / "t4.yaml").read_text())


def test_dry_run_keeps_the_shape_of_the_plan_and_loses_its_name():
    plan = dry(T4)
    assert {(p["config"], p["set"], p["level"]) for p in make_order(plan)} == {
        (p["config"], p["set"], p["level"]) for p in make_order(T4)
    }
    assert plan["platform"] == "mock"
    assert "заглушка" in plan["label"]


def test_the_plan_has_the_84_points_of_the_document():
    assert len(make_order(T4)) == 84


def test_both_entry_points_start_the_same_server():
    kaggle, compose = choose_engine(T4, "kaggle"), choose_engine(T4, "compose")
    assert {k: v for k, v in kaggle.items() if k != "engine"} == {k: v for k, v in compose.items() if k != "engine"}
    with pytest.raises(ValueError, match="--engine"):
        choose_engine(T4, None)


@pytest.mark.parametrize("name", ["t4", "metal"])
def test_the_model_is_named_once_in_a_plan(name):
    plan = yaml.safe_load((ROOT / "plans" / f"{name}.yaml").read_text())
    assert "--model" not in plan["common"] and "--revision" not in plan["common"]
    arguments = server_arguments({**plan, "model": "org/other", "revision": "abc"}, "base")
    assert arguments[:4] == ["--model", "org/other", "--revision", "abc"]
    assert arguments[-1] == "2048"


def test_the_stub_gets_no_vllm_arguments():
    assert server_arguments(dry(choose_engine(T4, "kaggle")), "base") == []


def test_the_report_names_the_kv_cache_of_each_server_start():
    text = (ROOT / "tests" / "data" / "metrics-vllm-0.35.0.txt").read_text()
    assert kv_cache_tokens(text) == 55008
    assert kv_cache_tokens("") is None


def test_the_cache_is_switched_off_for_the_dialogues_too():
    for plan in (T4, METAL):
        assert any(p["config"] == "cache_off" and p["set"] == "dialog_replay" for p in make_order(plan))
