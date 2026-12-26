"""The engine side of the joint run: which calls belong to which repeat, counted from saved samples."""

import json
from pathlib import Path

import pytest

from vlab.joint import repeats, summary, table

SAVED = Path(__file__).parent.parent / "results/joint"


def sample(second, done, cached, waiting=0):
    text = "\n".join([
        f'vllm:request_success_total{{reason="stop"}} {done}',
        f'vllm:prefix_cache_queries_total{{m="x"}} {done * 100}',
        f'vllm:prefix_cache_hits_total{{m="x"}} {cached}',
        f'vllm:num_requests_waiting{{m="x"}} {waiting}',
        'vllm:num_requests_running{m="x"} 1',
        f'vllm:request_queue_time_seconds_sum{{m="x"}} {done * 0.5}',
        f'vllm:request_queue_time_seconds_count{{m="x"}} {done}',
    ])
    return {"at": f"2026-12-26T00:00:{second:02d}+00:00", "metrics": text}


def test_repeats_are_cut_by_the_number_of_calls():
    samples = [sample(0, 0, 0), sample(1, 3, 0), sample(5, 3, 0), sample(6, 5, 160), sample(8, 7, 320, waiting=2),
               sample(20, 7, 320), sample(21, 9, 520), sample(23, 11, 720), sample(30, 11, 720)]
    first, second = repeats(samples, warmup_calls=3, calls=4, count=2)
    assert (first["from"], first["to"]) == ("00:00:05", "00:00:08")
    assert (second["from"], second["to"]) == ("00:00:20", "00:00:23")
    assert first["calls_per_s"] == pytest.approx(4 / 3)
    assert first["hit_share"] == pytest.approx(0.8) and second["hit_share"] == pytest.approx(1.0)
    assert first["waiting_max"] == 2 and first["queue_s"] == pytest.approx(0.5)


def test_a_missing_call_is_an_error_not_a_shorter_repeat():
    with pytest.raises(ValueError, match="7 calls"):
        repeats([sample(0, 3, 0), sample(1, 7, 0)], warmup_calls=3, calls=5, count=1)


@pytest.mark.skipif(not SAVED.exists(), reason="no joint run saved")
def test_saved_report_and_readme_agree_with_the_samples():
    found = summary(SAVED / "joint-1", json.loads((SAVED / "joint.json").read_text()))
    assert table(found) in (SAVED / "report.md").read_text()
