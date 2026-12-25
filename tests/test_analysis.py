import pytest

from vlab.analysis import queue_growth, sustainable_level, verdict
from vlab.metrics import Limits
from vlab.prom import delta_mean, delta_sum, metric_names, parse

LIMITS = Limits(ttft_s=2.0, tpot_s=0.045, error_share=0.01)


def samples(values):
    return [{"t_s": float(i), "waiting": v, "in_flight": v} for i, v in enumerate(values)]


def test_growing_queue_by_hand():
    # The queue gains 1 request every 2 s = 0.5 per second; 5% of 4 requests/s is 0.2.
    g = queue_growth(samples([i / 2 for i in range(20)]), offered_per_s=4.0)
    assert g["slope_per_s"] == pytest.approx(0.5)
    assert g["growing"] is True


def test_a_burst_that_drains_is_not_growth():
    assert queue_growth(samples([0, 0, 3, 6, 9, 6, 3, 0, 0, 0]), 4.0)["growing"] is False


def test_without_the_engine_gauge_in_flight_is_used_and_named():
    rows = [{"t_s": float(i), "waiting": None, "in_flight": i} for i in range(10)]
    g = queue_growth(rows, 4.0)
    assert (g["source"], g["growing"]) == ("client_in_flight", True)


def summary(ttft=1.0, tpot=0.02, errors=0.0):
    return {"ttft_s": {"p95": ttft, "n": 9}, "tpot_s": {"p95": tpot, "n": 9}, "error_share": errors}


CALM = {"growing": False}


@pytest.mark.parametrize(
    ("s", "growth", "reasons"),
    [
        (summary(), CALM, []),
        (summary(ttft=2.1), CALM, ["ttft"]),
        (summary(tpot=0.046), CALM, ["tpot"]),
        (summary(errors=0.02), CALM, ["errors"]),
        (summary(), {"growing": True}, ["queue"]),
        (summary(ttft=None), CALM, ["ttft"]),
    ],
)
def test_verdict(s, growth, reasons):
    assert verdict(s, growth, LIMITS) == reasons


def test_sustainable_level_needs_every_repeat_and_every_lower_level():
    ok, bad = [], ["ttft"]
    three = {1.0: 3, 2.0: 3, 3.0: 3}
    assert sustainable_level({1.0: [ok] * 3, 2.0: [ok] * 3, 3.0: [ok, bad, ok]}, three) == (2.0, "broken", 3.0)
    assert sustainable_level({1.0: [ok] * 3, 2.0: [ok, bad, ok], 3.0: [ok] * 3}, three) == (1.0, "broken", 2.0)
    assert sustainable_level({1.0: [bad] * 3}, {1.0: 3}) == (None, "broken", 1.0)
    assert sustainable_level({1.0: [ok] * 3, 3.0: [ok] * 3}, three) == (1.0, "incomplete", 2.0)
    assert sustainable_level({1.0: [ok] * 2}, {1.0: 3}) == (None, "incomplete", 1.0)
    assert sustainable_level({1.0: [ok] * 3}, {1.0: 3}) == (1.0, None, None)


BEFORE = """# HELP vllm:request_queue_time_seconds Queue time.
# TYPE vllm:request_queue_time_seconds histogram
vllm:request_queue_time_seconds_bucket{le="0.3",model_name="m"} 4.0
vllm:request_queue_time_seconds_count{model_name="m"} 4.0
vllm:request_queue_time_seconds_sum{model_name="m"} 1.0
# TYPE vllm:prefix_cache_hits counter
vllm:prefix_cache_hits_total{model_name="m",engine="0"} 100.0
vllm:prefix_cache_hits_created{model_name="m",engine="0"} 1.7e+09
"""
AFTER = (
    BEFORE.replace("_count{model_name=\"m\"} 4.0", "_count{model_name=\"m\"} 14.0")
    .replace("_sum{model_name=\"m\"} 1.0", "_sum{model_name=\"m\"} 6.0")
    .replace('engine="0"} 100.0', 'engine="0"} 350.0')
)


def test_prometheus_deltas_by_hand():
    a, b = parse(BEFORE), parse(AFTER)
    assert delta_mean(a, b, "vllm:request_queue_time_seconds") == pytest.approx(5.0 / 10)
    assert delta_sum(a, b, "vllm:prefix_cache_hits_total") == 250.0
    assert delta_sum(a, b, "vllm:absent_total") is None
    assert delta_mean(a, a, "vllm:request_queue_time_seconds") is None
    assert "vllm:request_queue_time_seconds_bucket" in metric_names(BEFORE)
