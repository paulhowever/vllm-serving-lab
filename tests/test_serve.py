"""The server of the joint run: the engine of a plan, watched while another project sends the load."""

import gzip
import json
import os
import signal
import subprocess
import sys
import urllib.request
from pathlib import Path

import yaml
from conftest import free_port

ROOT = Path(__file__).parent.parent


def test_serve_saves_metrics_until_it_is_stopped(tmp_path):
    plan = yaml.safe_load((ROOT / "plans/mock.yaml").read_text())
    plan["engine"]["port"] = free_port()
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan))
    out = tmp_path / "joint"
    config = next(iter(plan["configs"]))
    process = subprocess.Popen(
        [sys.executable, "-m", "vlab.serve", str(tmp_path / "plan.yaml"), "--config", config, "--out", str(out)],
        stdout=subprocess.PIPE, text=True, cwd=ROOT, env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    try:
        address = next(line for line in process.stdout if "ready" in line).split()[-1]
        for line in process.stdout:
            if "samples" in line:
                break
        assert urllib.request.urlopen(address.removesuffix("/v1") + "/health", timeout=5).status == 200
    finally:
        process.send_signal(signal.SIGINT)
        process.wait(60)
    lines = gzip.decompress((out / "metrics.jsonl.gz").read_bytes()).decode().splitlines()
    sample = json.loads(lines[0])
    assert sample["at"] and "vllm:num_requests_waiting" in sample["metrics"]
    assert json.loads((out / "environment.json").read_text())["platform"] == "mock"
