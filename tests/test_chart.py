"""The chart as Kubernetes would get it. Needs the helm program, no cluster and no Docker."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from vlab.runner import server_arguments

ROOT = Path(__file__).parent.parent
CHART = str(ROOT / "chart" / "vllm")
pytestmark = pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")


def helm(*args):
    return subprocess.run(["helm", *args], capture_output=True, text=True, check=True).stdout


def deployment(*args):
    docs = yaml.safe_load_all(helm("template", "lab", CHART, *args))
    return next(d for d in docs if d and d["kind"] == "Deployment")["spec"]["template"]["spec"]


def test_lint_is_clean():
    assert "0 chart(s) failed" in helm("lint", "--strict", CHART)
    assert "0 chart(s) failed" in helm("lint", "--strict", CHART, "-f", str(ROOT / "chart/values-kind.yaml"))


def test_one_gpu_is_requested():
    assert deployment()["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == 1


def test_image_is_pinned_by_digest():
    assert "vllm/vllm-openai:v0.35.0@sha256:" in deployment()["containers"][0]["image"]


def test_three_probes_look_at_health():
    c = deployment()["containers"][0]
    assert {c[f"{p}Probe"]["httpGet"]["path"] for p in ("startup", "readiness", "liveness")} == {"/health"}


def test_the_pod_outlives_the_drain_of_the_engine():
    spec = deployment("--set", "shutdown.drainSeconds=90")
    c = spec["containers"][0]
    assert "--shutdown-timeout=90" in c["args"]
    assert spec["terminationGracePeriodSeconds"] > c["lifecycle"]["preStop"]["sleep"]["seconds"] + 90


def test_settings_of_the_experiment_reach_the_engine():
    args = deployment("--set", "engine.prefixCaching=false", "--set", "engine.maxNumBatchedTokens=512")
    assert {"--no-enable-prefix-caching", "--max-num-batched-tokens=512"} <= set(args["containers"][0]["args"])
    assert "--enable-prefix-caching" in deployment()["containers"][0]["args"]


def test_the_chart_starts_the_server_of_the_plan():
    """Everything the plan gives the server in its base configuration is in the chart with the same value."""
    plan = yaml.safe_load((ROOT / "plans/t4.yaml").read_text())
    joined = " ".join(server_arguments(plan, "base")).replace(" --", "\n--").splitlines()
    assert {a.replace(" ", "=") for a in joined} <= set(deployment()["containers"][0]["args"])


def test_the_stub_on_kind_asks_for_no_gpu():
    c = deployment("-f", str(ROOT / "chart/values-kind.yaml"))["containers"][0]
    assert "nvidia.com/gpu" not in c["resources"]["limits"]
    assert not any("model" in a for a in c["args"])
