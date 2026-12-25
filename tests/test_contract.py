import hashlib
import json
from pathlib import Path

import jsonschema
import pytest

from vlab.contract import load_requests

CONTRACT = Path(__file__).parent.parent / "contract"


def sums():
    lines = (CONTRACT / "SHA256SUMS").read_text().split("\n")
    return [tuple(reversed(line.split(maxsplit=1))) for line in lines if line]


@pytest.mark.parametrize(("name", "digest"), sums())
def test_copy_is_byte_for_byte(name, digest):
    assert hashlib.sha256((CONTRACT / name).read_bytes()).hexdigest() == digest


def test_no_file_outside_the_sums():
    assert {p.name for p in CONTRACT.iterdir()} == {name for name, _ in sums()} | {"SHA256SUMS"}


def test_sample_matches_the_schema():
    schema = json.loads((CONTRACT / "requests.schema.json").read_text())
    for line in (CONTRACT / "sample.requests.jsonl").read_text().splitlines():
        jsonschema.validate(json.loads(line), schema)


def test_loader_keeps_every_field_the_server_needs():
    requests = load_requests(CONTRACT / "sample.requests.jsonl")
    assert [r["request_id"] for r in requests] == ["req-sample-0001", "req-sample-0002", "req-sample-0003"]
    assert requests[1]["body"]["messages"][-1]["content"] == "Да, оформляйте."
    assert requests[0]["body"]["max_tokens"] == 128
    assert requests[0]["body"]["temperature"] == 0


def test_expected_answers_are_refused_as_load():
    with pytest.raises(ValueError, match="messages"):
        load_requests(CONTRACT / "sample.expected.jsonl")
