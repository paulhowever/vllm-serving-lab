"""The first project's real export: valid, replayable, and the README says what it costs."""

import json
from pathlib import Path

import jsonschema
import pytest
import yaml

from vlab.contract import load_requests
from vlab.message_cost import cost, table
from vlab.prompts import ChatTokenizer
from vlab.runner import Requests

ROOT = Path(__file__).parent.parent
EXPORT = ROOT / "export"
PLANS = {
    "plans/metal-export.yaml": "requests", "plans/metal-export-3b.yaml": "requests",
    "plans/metal-agent-3b.yaml": "requests.agent-arm",
}


def rows(name):
    return [json.loads(line) for line in (EXPORT / f"{name}.v1.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("name", ["requests", "requests.agent-arm", "expected"])
def test_export_matches_the_contract(name):
    schema = json.loads((ROOT / f"contract/{name.split('.')[0]}.schema.json").read_text())
    check = jsonschema.Draft202012Validator(schema)
    assert [e.message for row in rows(name) for e in check.iter_errors(row)] == []


def test_every_client_message_of_the_answer_key_has_a_model_call():
    asked = {(r["scenario_id"], r["turn"]) for r in rows("requests")}
    assert {(r["scenario_id"], r["turn"]) for r in rows("expected")} == asked


def test_the_answer_key_cannot_be_used_as_load():
    with pytest.raises(ValueError, match="for scoring"):
        load_requests(EXPORT / "expected.v1.jsonl")


def test_cost_of_a_message_by_hand():
    def call(turn, number, tokens_in, tokens_out):
        return {"scenario_id": "a", "split": "dev", "turn": turn, "call": number,
                "tokens_in": tokens_in, "tokens_out": tokens_out, "max_tokens": 160}

    found = cost([call(1, 1, 100, 10), call(2, 1, 200, 20), call(2, 2, 300, 30)])
    assert found["messages"] == 2 and found["calls"] == {1: 1, 2: 1}
    assert found["input_per_message"]["max"] == 500 and found["output_per_message"]["max"] == 50
    # (30 - 6) / 2 calls = 12 s for one; 2 s to the first token leaves 10 s for 159 tokens
    assert found["tpot_ms"] == pytest.approx(10_000 / 159)


def test_readme_shows_the_cost_of_the_real_messages():
    assert table(cost(rows("requests"))) in (ROOT / "README.md").read_text()


@pytest.mark.parametrize("path", PLANS)
def test_the_window_holds_the_longest_request_and_its_answer(path):
    plan = yaml.safe_load((ROOT / path).read_text())
    assert plan["dialog_export"] == f"export/{PLANS[path]}.v1.jsonl"
    window = int(plan["common"][plan["common"].index("--max-model-len") + 1])
    count = ChatTokenizer.load().count_chat  # not the log: Ollama may have cut a prompt before counting it
    assert max(count(r["messages"], r.get("tools")) + r["max_tokens"] for r in rows(PLANS[path])) <= window
    if any(r.get("tools") for r in rows(PLANS[path])):
        assert "--enable-auto-tool-choice" in plan["common"]  # without it vLLM refuses a request with tools


def test_requests_left_out_are_named_with_a_reason():
    plan = yaml.safe_load((ROOT / "plans/metal-agent-3b.yaml").read_text())
    taken = Requests(plan).take("dialog_replay", 38, "x")
    left = {r["request_id"].split("#")[0] for r in taken}
    assert len(left) == 38 and not left & set(plan["dialog_skip"])
    assert all(plan["dialog_skip"].values())


def test_a_wrong_name_in_the_skip_list_is_refused():
    plan = yaml.safe_load((ROOT / "plans/metal-agent-3b.yaml").read_text())
    with pytest.raises(ValueError, match="no-such-request"):
        Requests({**plan, "dialog_skip": {"no-such-request": "typo"}}).take("dialog_replay", 1, "x")
