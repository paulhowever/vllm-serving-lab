import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "kaggle"))
import run_kaggle  # noqa: E402

SMI = "| NVIDIA-SMI {0}.10   Driver Version: {0}.10   CUDA Version: 13.0 |"


@pytest.mark.parametrize(("driver", "vllm"), [(580, "0.35.0"), (610, "0.35.0"), (570, "0.32.0"), (535, "0.32.0")])
def test_build_is_chosen_by_the_driver(driver, vllm):
    assert run_kaggle.choose_build(SMI.format(driver))["vllm"] == vllm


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


def test_the_hard_stop_is_the_budget_of_the_plan():
    assert yaml.safe_load((ROOT / "plans" / "t4.yaml").read_text())["budget_s"] == run_kaggle.HARD_STOP_S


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
