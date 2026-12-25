"""One short run against the stub, shared by the tests that read saved results."""

import copy
import socket
from pathlib import Path

import pytest
import yaml

from vlab.runner import run_plan

PLAN = yaml.safe_load((Path(__file__).parent.parent / "plans" / "mock.yaml").read_text())
with socket.socket() as probe:  # one free port per test session: two sessions at once must not meet
    probe.bind(("127.0.0.1", 0))
    PORT = probe.getsockname()[1]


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
