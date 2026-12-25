"""What a run and its report do when something goes wrong. Each case was found by a review before the first real run."""

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import yaml
from conftest import free_port, small

from vlab import report, runner
from vlab.launcher import Server, ServerError
from vlab.report import RefusedError, limits_found, limits_table, load_run, render
from vlab.runner import Run, run_plan
from vlab.schedule import exact_offsets

ROOT = Path(__file__).parent.parent
SMI = "| NVIDIA-SMI 580.95.05   Driver Version: 580.95.05 |"


def quick(**changes):
    plan = small(**changes)
    plan["selfcheck"] = {"duration_s": 0.5, "limit_ms": 50}
    plan["calibration"] = {**plan["calibration"], "warmup_s": 0.2, "measure_s": 1}
    plan["point"] = {"warmup_s": 0.2, "measure_s": 1, "timeout_s": 10}
    return plan


def test_a_dead_server_costs_one_point_and_is_named(tmp_path, monkeypatch):
    original, calls = Run.measure, []

    def dying(self, point, rate):
        calls.append(point["id"])
        if len(calls) == 1:
            self.server.stop()
        original(self, point, rate)

    monkeypatch.setattr(Run, "measure", dying)
    run_plan(quick(), tmp_path)
    state = json.loads((tmp_path / "run.json").read_text())
    assert state["done"] == calls[1:] and len(calls) == 2
    assert [n["id"] for n in state["not_done"]] == calls[:1]
    assert calls[0] in render(load_run(tmp_path)).split("## Что не сделано")[1]


def test_a_broken_configuration_does_not_stop_the_others(tmp_path):
    plan = quick()
    plan["configs"]["broken"] = ["--no-such-flag"]
    plan["blocks"] = [{"name": "B1", "configs": ["base", "broken"], "sets": ["short"], "levels": [0.3, 0.5, 0.7],
                       "repeats": 1}]
    run_plan(plan, tmp_path)
    state = json.loads((tmp_path / "run.json").read_text())
    assert len(state["done"]) == 3 and len(state["not_done"]) == 3
    assert "does not start" in state["not_done"][-1]["reason"]


def test_an_interrupted_run_is_never_called_complete(run_dir, tmp_path):
    out = tmp_path / "cut"
    shutil.copytree(run_dir, out)
    gone = next((out / "points").iterdir())
    (gone / "point.json").unlink()
    (out / "run.json").unlink()
    left = render(load_run(out)).split("## Что не сделано")[1]
    assert gone.name in left and "Все точки плана измерены" not in left


def test_the_budget_stops_after_a_measured_point(tmp_path, monkeypatch):
    original = Run.measure

    def slow(self, point, rate):
        original(self, point, rate)
        self.started -= 10_000

    monkeypatch.setattr(Run, "measure", slow)
    run_plan(quick(), tmp_path)
    state = json.loads((tmp_path / "run.json").read_text())
    assert (len(state["done"]), [n["reason"] for n in state["not_done"]]) == (1, ["time budget"])


def test_calibration_does_not_run_out_of_requests(tmp_path):
    plan = quick()
    plan["calibration"]["requests"] = 5
    run_plan(plan, tmp_path)
    assert json.loads((tmp_path / "calibration.json").read_text())["sets"]["short"]["capacity_per_s"] > 15


def test_a_resumed_run_refuses_another_engine(run_dir, tmp_path):
    out = tmp_path / "resumed"
    shutil.copytree(run_dir, out)
    env = json.loads((out / "environment.json").read_text())
    env["engine"]["version"] = "0.0.1"
    (out / "environment.json").write_text(json.dumps(env))
    (next((out / "points").iterdir()) / "point.json").unlink()
    with pytest.raises(ValueError, match="engine"):
        run_plan(small(), out)


def relabelled(run_dir, tmp_path, platform, plan_changes, env_changes):
    out = tmp_path / "relabelled"
    shutil.copytree(run_dir, out)
    plan = yaml.safe_load((out / "plan.yaml").read_text())
    (out / "plan.yaml").write_text(yaml.safe_dump({**plan, "platform": platform, **plan_changes}))
    env = json.loads((out / "environment.json").read_text())
    (out / "environment.json").write_text(json.dumps({**env, "platform": platform, **env_changes}))
    return load_run(out)


def test_the_title_names_the_card_that_was_there(run_dir, tmp_path):
    engine = {"name": "vllm", "version": "0.35.0", "served_model": "org/m"}
    run = relabelled(run_dir, tmp_path, "nvidia", {"label": "vLLM на NVIDIA T4", "model": "org/m"}, {
        "nvidia_smi": SMI, "gpu": "NVIDIA A100-SXM4-80GB, 81920 MiB, 580.95.05, 8.0", "engine": engine,
        "model": "org/m", "revision": "abc",
    })
    title = render(run).splitlines()[0]
    assert "A100" in title and "T4" not in title


@pytest.mark.parametrize(
    "engine",
    [
        {"name": "vllm", "version": None, "served_model": "org/m"},
        {"name": "vllm", "version": "0.35.0", "served_model": "replay"},
    ],
)
def test_a_replay_is_not_a_metal_result(run_dir, tmp_path, engine):
    run = relabelled(run_dir, tmp_path, "metal", {"model": "org/m"}, {"engine": engine, "chip": "Apple M5"})
    with pytest.raises(RefusedError, match="engine"):
        render(run)


def test_a_limit_needs_every_planned_repeat(run_dir):
    run = load_run(run_dir)
    assert limits_found(run)[0]["sustainable_per_s"] is not None
    run["plan"]["blocks"][0]["repeats"] = 3
    assert limits_found(run)[0]["sustainable_per_s"] is None
    assert "повторов 1 из 3" in limits_table(run)


def test_a_limit_below_the_lowest_level_is_not_called_zero(run_dir):
    run = load_run(run_dir)
    for point in run["points"]:
        point["broken"] = ["ttft"]
    assert "ниже не измеряли" in limits_table(run)


@pytest.mark.parametrize("seed", range(20))
def test_the_sent_rate_is_the_planned_rate(seed):
    offsets = exact_offsets(0.75, 15, 75, seed)
    assert offsets == sorted(offsets) and offsets[-1] < 90
    assert sum(o < 15 for o in offsets) == 11 and sum(o >= 15 for o in offsets) == 56


def test_a_small_difference_is_not_beyond_the_spread(run_dir, monkeypatch):
    run = load_run(run_dir)
    run["plan"]["calibration"]["config"] = "base"
    base = run["points"][0]

    def with_ttft(config, value, repeat):
        client = {**base["client"], "ttft_s": {"p50": value, "p95": value, "n": 9}}
        return {**base, "config": config, "client": client, "repeat": repeat}

    for factor, expected in ((1.05, False), (1.5, True)):
        run["points"] = [with_ttft("base", 1 + i / 1000, i) for i in range(3)]
        run["points"] += [with_ttft("other", factor + i / 1000, i) for i in range(3)]
        found = next(c for c in report.comparison(run) if c["metric"] == "ttft_s")
        assert found["beyond_spread"] is expected


def test_a_late_client_spoils_the_point(run_dir, tmp_path):
    out = tmp_path / "late"
    shutil.copytree(run_dir, out)
    folder = next(p for p in (out / "points").iterdir() if p.name.endswith("0.5"))
    rows = [json.loads(line) for line in runner.read_gz(folder / "records.jsonl.gz").splitlines()]
    for row in rows:
        for key in ("sent_s", "first_token_s", "last_token_s", "end_s"):
            row[key] += 0.05
    runner.write_gz(folder / "records.jsonl.gz", "".join(json.dumps(r) + "\n" for r in rows))
    point = next(p for p in load_run(out)["points"] if p["level"] == 0.5)
    assert "client" in point["broken"]
    assert "клиент опоздал" in render(load_run(out))


def test_a_compose_server_that_exited_is_noticed_at_once(tmp_path, monkeypatch):
    calls = []

    def compose(self, *action, args=None):
        calls.append(action[0])
        return {"ps": "abc123\n", "logs": "CUDA out of memory\n"}.get(action[0], "")

    monkeypatch.setattr(Server, "_compose", compose)
    engine = {"launcher": "compose", "project": "p", "file": "f", "service": "vllm", "port": 18251,
              "ready_timeout_s": 30}
    with pytest.raises(ServerError, match="out of memory"):
        Server(engine, "m", tmp_path).start([])
    assert calls.index("logs") < calls.index("rm")


def test_stopping_twice_keeps_the_log_of_a_failed_container(tmp_path, monkeypatch):
    class Fake(Server):
        up = False

        def _compose(self, *action, args=None):
            self.up = {"up": True, "rm": False}.get(action[0], self.up)
            return {"ps": "abc123\n", "logs": "CUDA out of memory\n"}.get(action[0], "") if self.up else ""

    engine = {"launcher": "compose", "project": "p", "file": "f", "service": "vllm", "port": free_port(),
              "ready_timeout_s": 30}
    server = Fake(engine, "m", tmp_path)
    server.stop()
    with pytest.raises(ServerError):
        server.start([])
    server.stop()
    assert "out of memory" in (tmp_path / "server-01.log").read_text()


def test_a_child_that_outlives_the_server_is_stopped_too(tmp_path):
    port = free_port()
    parent = ("import subprocess,sys;"
              f"subprocess.Popen([sys.executable,'-m','vlab.mock_server','--port','{port}']).wait()")
    server = Server({"launcher": "process", "command": ["{python}", "-c", parent], "port": port,
                     "ready_timeout_s": 10}, "m", tmp_path)
    server.start([])
    os.kill(server._process.pid, signal.SIGKILL)
    server._process.wait()
    server.stop()
    server.start([])
    server.stop()


def test_a_calibration_with_failures_is_repeated_not_saved(tmp_path, monkeypatch):
    original, runs = runner.closed_loop, []
    plan = quick()
    plan["calibration"]["measure_s"] = 2
    run = Run(plan, tmp_path)

    async def dying(*args, **kwargs):
        runs.append(1)
        if len(runs) == 1:
            threading.Timer(0.8, os.killpg, (run.server._process.pid, signal.SIGKILL)).start()
        return await original(*args, **kwargs)

    monkeypatch.setattr(runner, "closed_loop", dying)
    run.run()
    assert len(runs) == 2
    saved = json.loads((tmp_path / "calibration.json").read_text())["sets"]["short"]["capacity_per_s"]
    assert saved == pytest.approx(4 / 0.177, rel=0.2)


def test_a_set_that_cannot_be_calibrated_is_named_and_the_rest_is_measured(tmp_path, monkeypatch):
    original = runner.closed_loop

    async def failing(url, requests, *args, **kwargs):
        result = await original(url, requests, *args, **kwargs)
        if result.records[0].load_type == "short":
            result.records[0].status = "http_error"
        return result

    monkeypatch.setattr(runner, "closed_loop", failing)
    plan = quick()
    plan["blocks"] = [{"name": "B1", "configs": ["base"], "sets": ["short", "dialog_replay"], "levels": [0.5],
                       "repeats": 1}]
    run_plan(plan, tmp_path)
    state = json.loads((tmp_path / "run.json").read_text())
    assert state["done"] == ["r1-base-dialog_replay-0.5"]
    assert "calibration" in state["not_done"][0]["reason"]
    assert "short" not in json.loads((tmp_path / "calibration.json").read_text())["sets"]


def test_a_missing_run_is_refused_in_one_line(tmp_path):
    command = [sys.executable, "-m", "vlab.report", str(tmp_path / "nvidia-t4")]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode != 0
    assert "нет сохранённого прогона" in done.stderr and "Traceback" not in done.stderr


def test_numbers_are_printed_the_same_way_everywhere():
    assert [report.number(v) for v in (None, -0.001, -0.05, 1.5)] == ["—", "0,00", "−0,05", "1,50"]


def test_logs_of_an_earlier_run_are_kept(tmp_path):
    (tmp_path / "server-01.log").write_text("old")
    assert Server({"launcher": "external"}, "m", tmp_path).starts == 1
