"""One short run against the stub, shared by the tests that read saved results."""

import copy
import socket
from pathlib import Path

import pytest
import yaml

from vlab.runner import run_plan

PLAN = yaml.safe_load((Path(__file__).parent.parent / "plans" / "mock.yaml").read_text())


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


PORT = free_port()  # one per test session: two sessions at once must not meet


def small(**changes):
    plan = copy.deepcopy(PLAN)
    plan["blocks"] = [{"name": "B1", "configs": ["base"], "sets": ["short"], "levels": [0.5, 1.4], "repeats": 1}]
    plan["point"] = {"warmup_s": 0.5, "measure_s": 3, "timeout_s": 30}
    plan["selfcheck"]["duration_s"] = 1
    plan["engine"]["port"] = PORT
    return {**plan, **changes}


@pytest.fixture(scope="session")
def run_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    run_plan(small(), out)
    return out
