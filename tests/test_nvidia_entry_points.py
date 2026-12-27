import base64
import io
import json
import re
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import pytest
import yaml
from conftest import small

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "kaggle"))
import run_kaggle  # noqa: E402

SMI = "| NVIDIA-SMI {0}.10   Driver Version: {0}.10   CUDA Version: 13.0 |"


@pytest.mark.parametrize(("driver", "vllm"), [(580, "0.35.0"), (610, "0.35.0"), (570, "0.32.0"), (535, "0.32.0")])
def test_build_is_chosen_by_the_driver(driver, vllm):
    assert run_kaggle.choose_build(SMI.format(driver))["vllm"] == vllm


def test_the_new_build_comes_from_pypi_and_the_old_one_from_its_cuda_index():
    """The cu130 index of PyTorch has no torchaudio 2.11.1, which vLLM 0.35.0 needs: the first start on Colab failed."""
    assert run_kaggle.packages(run_kaggle.NEW) == ["vllm==0.35.0"]
    old = run_kaggle.packages(run_kaggle.OLD)
    assert old[0] == "vllm==0.32.0"
    assert "https://wheels.vllm.ai/0.32.0/cu129" in old and "--torch-backend=cu129" in old


def test_a_dry_run_notices_packages_that_cannot_be_installed(tmp_path):
    fake = tmp_path / "uv"
    fake.write_text('#!/bin/sh\necho "$@" >> "$0.calls"\ncat > /dev/null\nexit 1\n')
    fake.chmod(0o755)
    with pytest.raises(subprocess.CalledProcessError):
        run_kaggle.check_packages([str(fake)])
    assert "pip compile" in (tmp_path / "uv.calls").read_text()


@pytest.mark.parametrize("build", [run_kaggle.NEW, run_kaggle.OLD], ids=lambda b: b["vllm"])
def test_vllm_is_installed_together_with_its_benchmark(tmp_path, build):
    """`vllm bench serve` needs an extra: on the T4 the comparison with it failed after 84 measured points."""
    fake = tmp_path / "uv"
    fake.write_text('#!/bin/sh\necho "$@" >> "$0.calls"\ncat >> "$0.input"\n')
    fake.chmod(0o755)
    run_kaggle.install_vllm([str(fake)], "some/python", build)
    (command,) = (tmp_path / "uv.calls").read_text().splitlines()
    assert f"vllm[bench]=={build['vllm']}" in command.split()
    assert ("--torch-backend=cu129" in command) == (build is run_kaggle.OLD)
    run_kaggle.check_packages([str(fake)])
    assert f"vllm[bench]=={build['vllm']}" in (tmp_path / "uv.input").read_text()


@pytest.mark.parametrize("smi", ["", SMI.format(470)])
def test_no_card_or_an_old_driver_stops_the_script(smi):
    with pytest.raises(SystemExit):
        run_kaggle.choose_build(smi)


def test_template_without_payload_refuses_to_run():
    with pytest.raises(SystemExit, match="kaggle-bundle"):
        run_kaggle.main()


def test_a_failed_run_is_still_packed(tmp_path):
    out = tmp_path / "nvidia-t4"
    out.mkdir()
    (out / "records.txt").write_text("saved before the crash")
    with pytest.raises(SystemExit, match=r"vlab\.runner ended with code 1"):
        run_kaggle.finish(out, "false", "plans/t4.yaml")
    assert (tmp_path / "nvidia-t4.zip").exists()


def test_a_run_past_the_hard_stop_is_cut_and_still_packed(tmp_path):
    out = tmp_path / "nvidia-t4"
    out.mkdir()
    (out / "records.txt").write_text("saved before the stop")
    slow = tmp_path / "slow"
    slow.write_text('#!/bin/sh\n[ "$2" = vlab.runner ] && exec sleep 30\nexit 0\n')
    slow.chmod(0o755)
    started = time.monotonic()
    with pytest.raises(SystemExit, match="stopped at the time limit"):
        run_kaggle.finish(out, str(slow), "plans/t4.yaml", stop_after_s=1)
    assert time.monotonic() - started < 10
    assert (tmp_path / "nvidia-t4.zip").exists()


def test_everything_fits_into_four_and_a_half_hours():
    """Measuring stops first, then the report and the archive still have time."""
    budget = yaml.safe_load((ROOT / "plans" / "t4.yaml").read_text())["budget_s"]
    assert budget <= run_kaggle.HARD_STOP_S
    whole = run_kaggle.HARD_STOP_S + run_kaggle.GRACE_S + run_kaggle.REPORT_S + 300
    assert whole <= run_kaggle.SESSION_S <= 4.5 * 3600 - 620  # three failed starts have used up to 620 s


def test_a_session_without_network_still_shows_its_card(tmp_path, monkeypatch, capsys):
    sys.path.insert(0, str(ROOT / "kaggle"))
    import build

    def no_network(_):
        raise SystemExit("no network")

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VLAB_DRY_RUN", raising=False)
    monkeypatch.setattr(run_kaggle, "WORK", tmp_path)
    monkeypatch.setattr(run_kaggle, "PAYLOAD", build.payload())
    monkeypatch.setattr(run_kaggle, "check_network", no_network)
    monkeypatch.setattr(run_kaggle, "card", lambda: SMI.format(580))
    with pytest.raises(SystemExit, match="no network"):
        run_kaggle.main()
    assert "Driver Version: 580.10" in capsys.readouterr().out


def test_a_session_without_a_card_still_reports_the_network(tmp_path, monkeypatch, capsys):
    """Version 3 on Kaggle stopped at a missing nvidia-smi and left the network unknown."""
    sys.path.insert(0, str(ROOT / "kaggle"))
    import build

    monkeypatch.setattr(run_kaggle, "WORK", tmp_path)
    monkeypatch.setattr(run_kaggle, "PAYLOAD", build.payload())
    monkeypatch.setattr(run_kaggle, "SMI_PLACES", [str(tmp_path / "nowhere")])
    monkeypatch.setattr(run_kaggle, "check_network", lambda urls: print("network checked"))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="no driver"):
        run_kaggle.main()
    out = capsys.readouterr().out
    assert "nvidia-smi: not found" in out and "/dev/nvidia*: none" in out and "network checked" in out


def test_nvidia_smi_outside_the_path_is_found_and_put_on_it(tmp_path, monkeypatch):
    smi = tmp_path / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 'Driver Version: 580.10'\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(run_kaggle, "SMI_PLACES", [str(tmp_path)])
    assert "580.10" in run_kaggle.card()
    assert subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout  # the report calls it by name


def test_an_installation_step_is_tried_again(tmp_path, monkeypatch):
    monkeypatch.setattr(run_kaggle, "PAUSE_S", 0)
    flaky = tmp_path / "flaky"
    flaky.write_text('#!/bin/sh\necho x >> "$1"\n[ $(wc -l < "$1") -ge 3 ]\n')
    flaky.chmod(0o755)
    run_kaggle.install(str(flaky), str(tmp_path / "count"))
    assert (tmp_path / "count").read_text().count("x") == 3
    with pytest.raises(subprocess.CalledProcessError):
        run_kaggle.install("false")


def test_no_network_ends_the_session_early_and_names_the_host(monkeypatch, capsys):
    monkeypatch.setattr(run_kaggle, "PAUSE_S", 0)
    with pytest.raises(SystemExit, match=r"127\.0\.0\.1:9"):
        run_kaggle.check_network(["http://127.0.0.1:9/x"])


def test_a_hanging_installation_is_stopped(monkeypatch):
    monkeypatch.setattr(run_kaggle, "INSTALL_S", 0.5)
    with pytest.raises(subprocess.TimeoutExpired):
        run_kaggle.run("sleep", "20")


def test_the_bundle_holds_only_what_the_run_needs():
    sys.path.insert(0, str(ROOT / "kaggle"))
    import build

    with zipfile.ZipFile(io.BytesIO(base64.b64decode(build.payload()))) as archive:
        names = archive.namelist()
    allowed = r"pyproject\.toml|uv\.lock|src/vlab/\w+\.py|plans/t4\.yaml|contract/sample\.requests\.jsonl"
    assert [n for n in names if not re.fullmatch(allowed, n)] == []


def test_a_terminated_run_stops_its_server_and_says_what_is_left(tmp_path):
    plan = small()
    plan["point"] = {"warmup_s": 1, "measure_s": 30, "timeout_s": 30}
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan))
    out = tmp_path / "run"
    runner = subprocess.Popen([sys.executable, "-m", "vlab.runner", str(tmp_path / "plan.yaml"), "--out", str(out)])
    deadline = time.monotonic() + 40
    while not list(out.glob("schedules/*.json")) and time.monotonic() < deadline:
        time.sleep(0.2)
    time.sleep(1)
    runner.terminate()
    assert runner.wait(timeout=20) != 0
    assert (out / "run.json").exists()
    with pytest.raises(OSError):
        urllib.request.urlopen(f"http://127.0.0.1:{plan['engine']['port']}/health", timeout=2)


SIGNAL_WHILE_AN_OBJECT_IS_DELETED = """
import os, signal
from vlab import load, runner

class Dying:
    def __del__(self):
        os.kill(os.getpid(), signal.SIGTERM)
        sum(range(1000))  # the handler runs in here

real = load.parse  # called at every poll of /metrics, inside the event loop
load.parse = lambda text: (Dying(), real(text))[1]
runner.main()
"""


def test_a_signal_during_a_deletion_is_not_lost(tmp_path):
    """Python ignores what is raised in `__del__`: on CI the run went on as if nobody had asked it to stop."""
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(small()))
    out = tmp_path / "run"
    done = subprocess.run(
        [sys.executable, "-c", SIGNAL_WHILE_AN_OBJECT_IS_DELETED, str(tmp_path / "plan.yaml"), "--out", str(out)],
        capture_output=True, text=True, timeout=60,
    )
    assert done.returncode != 0, done.stdout + done.stderr[-600:]
    assert "stopped by a signal" in done.stderr and "Exception ignored" not in done.stderr
    assert (out / "run.json").exists()


def test_bundle_is_one_private_t4_script(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "kaggle/build.py"), "--out", str(tmp_path)], check=True)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert (meta["is_private"], meta["machine_shape"], meta["enable_gpu"]) == ("true", "NvidiaTeslaT4", "true")
    script = (tmp_path / meta["code_file"]).read_text()
    compile(script, "kernel", "exec")
    assert "/Users/" not in script
    assert len(script) < 500_000


def test_compose_runs_the_version_of_the_plan_document():
    image = yaml.safe_load((ROOT / "compose.nvidia.yaml").read_text())["services"]["vllm"]["image"]
    assert re.fullmatch(r"vllm/vllm-openai:v0\.35\.0@sha256:[0-9a-f]{64}", image)
    assert run_kaggle.NEW["vllm"] == "0.35.0"
    assert "vLLM 0.35.0" in (ROOT / "docs" / "plan.md").read_text()
