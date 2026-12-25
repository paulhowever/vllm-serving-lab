"""The dashboard may only ask for metrics that a real server of the pinned version exports."""

import json
import re
from pathlib import Path

import yaml

from vlab.prom import metric_names

ROOT = Path(__file__).parent.parent
BOARD = json.loads((ROOT / "observability/grafana/dashboards/vllm.json").read_text())
SAMPLE = (ROOT / "tests/data/metrics-vllm-0.35.0.txt").read_text()


def expressions():
    return [t["expr"] for p in BOARD["panels"] for t in p["targets"]]


def test_every_metric_of_the_dashboard_is_in_the_saved_sample():
    present = metric_names(SAMPLE)
    asked = {name for e in expressions() for name in re.findall(r"\b[a-z]+:[a-zA-Z0-9_:]+", e)}
    assert len(asked) >= 15
    assert asked - present == set()


def test_the_sample_is_of_a_real_engine_and_not_of_the_stub():
    assert "Simulated by the SSE mock" not in SAMPLE
    assert "vllm:cache_config_info" in SAMPLE


def test_panels_use_the_provisioned_data_source():
    path = ROOT / "observability/grafana/provisioning/datasources/prometheus.yml"
    uid = yaml.safe_load(path.read_text())["datasources"][0]["uid"]
    assert {t["datasource"]["uid"] for p in BOARD["panels"] for t in p["targets"]} == {uid}


def test_images_are_pinned_and_ports_are_local():
    for name in ("compose.observability.yaml", "compose.nvidia.yaml"):
        for service in yaml.safe_load((ROOT / name).read_text())["services"].values():
            assert re.search(r":v?\d+\.\d+\.\d+@sha256:[0-9a-f]{64}$", service["image"])
            assert all(port.startswith("127.0.0.1:") for port in service["ports"])
