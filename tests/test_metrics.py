"""Formulas against a calculation done by hand.

Six requests, limits TTFT 2.0 s and TPOT 0.045 s. Times in seconds on one clock:

id  scheduled  first  last   end    tokens  TTFT  TPOT               total
a   0.0        0.5    1.5    1.6    101     0.5   1.0/100 = 0.010    1.6
b   1.0        2.0    4.0    4.0     51     1.0   2.0/50  = 0.040    3.0
c   2.0        4.5    6.5    6.6    101     2.5   2.0/100 = 0.020    4.6   TTFT over the limit
d   3.0        3.5    3.5    3.5      1     0.5   none, one token    0.5
e   4.0        5.0    9.0    9.1     51     1.0   4.0/50  = 0.080    5.1   TPOT over the limit
f   5.0        HTTP 429 at 5.1

Window: last end 9.1 - first scheduled 0.0 = 9.1 s.
Output tokens/s: (101 + 51 + 101 + 1 + 51) / 9.1 = 305 / 9.1.
In limits: a, b, d = 3 requests, 3 / 9.1 per second, 3 of 6 requests.
TTFT sorted 0.5 0.5 1.0 1.0 2.5: p50 = 1.0; p95 at position 0.95 * 4 = 3.8 -> 1.0 + 0.8 * 1.5 = 2.2.
TPOT sorted 0.010 0.020 0.040 0.080: p50 = 0.030; p95 at 2.85 -> 0.040 + 0.85 * 0.040 = 0.074.
Total sorted 0.5 1.6 3.0 4.6 5.1: p50 = 3.0; p95 at 3.8 -> 4.6 + 0.8 * 0.5 = 5.0.
Errors: 1 of 6.
"""

import pytest

from vlab.metrics import Limits, RequestRecord, percentile, summarize


def rec(rid, scheduled, first, last, end, tokens, status="ok", **kw):
    return RequestRecord(
        request_id=rid, scheduled_s=scheduled, sent_s=scheduled, first_token_s=first, last_token_s=last,
        end_s=end, status=status, output_tokens=tokens, prompt_tokens=10, **kw,
    )


def hand_set():
    return [
        rec("a", 0.0, 0.5, 1.5, 1.6, 101),
        rec("b", 1.0, 2.0, 4.0, 4.0, 51),
        rec("c", 2.0, 4.5, 6.5, 6.6, 101),
        rec("d", 3.0, 3.5, 3.5, 3.5, 1),
        rec("e", 4.0, 5.0, 9.0, 9.1, 51),
        rec("f", 5.0, None, None, 5.1, None, status="http_error", http_status=429),
    ]


LIMITS = Limits(ttft_s=2.0, tpot_s=0.045, error_share=0.01)


def test_hand_calculation():
    s = summarize(hand_set(), LIMITS)
    assert s["window_s"] == pytest.approx(9.1)
    assert s["ttft_s"] == {"n": 5, "p50": pytest.approx(1.0), "p95": pytest.approx(2.2)}
    assert s["tpot_s"] == {"n": 4, "p50": pytest.approx(0.030), "p95": pytest.approx(0.074)}
    assert s["total_s"] == {"n": 5, "p50": pytest.approx(3.0), "p95": pytest.approx(5.0)}
    assert s["output_tokens"] == 305
    assert s["output_tokens_per_s"] == pytest.approx(305 / 9.1)
    assert (s["in_limits"], s["finished"]) == (3, 6)
    assert s["in_limits_per_s"] == pytest.approx(3 / 9.1)
    assert (s["errors"], s["error_share"]) == (1, pytest.approx(1 / 6))
    assert s["errors_by_kind"] == {"http_429": 1}


def test_one_token_answers_are_left_out_of_tpot_and_counted_apart():
    s = summarize(hand_set(), LIMITS)
    assert s["one_token_answers"] == 1
    assert s["tpot_s"]["n"] == s["ok"] - s["one_token_answers"]


def test_latency_counts_from_the_schedule_not_from_the_send():
    late = RequestRecord(
        request_id="late", scheduled_s=10.0, sent_s=11.0, first_token_s=11.5, last_token_s=12.0, end_s=12.0,
        status="ok", output_tokens=2, prompt_tokens=5,
    )
    assert late.ttft_s == pytest.approx(1.5)
    assert late.ttft_from_send_s == pytest.approx(0.5)
    assert late.total_s == pytest.approx(2.0)
    assert late.send_lag_s == pytest.approx(1.0)


def test_unknown_token_count_is_not_guessed():
    s = summarize([rec("x", 0.0, 0.5, 1.0, 1.0, None)], LIMITS)
    assert s["tpot_s"]["n"] == 0
    assert s["tpot_s"]["p95"] is None
    assert s["tokens_unknown"] == 1
    assert s["in_limits"] == 0


def test_a_saved_tool_call_with_fewer_events_than_tokens_is_not_timed():
    """Records saved before the field `tool_call` say it with finish_reason."""
    hidden = rec("t", 0.0, 1.4, 1.5, 1.5, 16, content_events=2, finish_reason="tool_calls")
    seen = rec("v", 0.0, 0.5, 1.0, 1.0, 16, content_events=16, finish_reason="tool_calls")
    text = rec("a", 0.0, 0.5, 1.5, 1.6, 101, content_events=30, finish_reason="stop")  # several tokens in an event
    s = summarize([hidden, seen, text], LIMITS)
    assert (s["timing_hidden"], s["finished"], s["judged"], s["in_limits"]) == (1, 3, 2, 2)
    assert s["in_limits_share"] == 1.0
    assert (s["ttft_s"]["n"], s["tpot_s"]["n"], s["total_s"]["n"]) == (2, 2, 3)
    assert s["output_tokens"] == 133  # its tokens were produced, only their moments are unknown


def test_cancelled_requests_are_neither_errors_nor_latency():
    records = [rec("a", 0.0, 0.5, 1.5, 1.6, 101), rec("z", 0.5, 1.0, 1.2, 1.2, None, status="cancelled")]
    s = summarize(records, LIMITS)
    assert (s["cancelled"], s["errors"], s["finished"], s["ttft_s"]["n"]) == (1, 0, 1, 1)


def test_warmup_is_left_out():
    warm = rec("w", 0.0, 9.0, 9.5, 9.5, 5, warmup=True)
    s = summarize([warm, rec("a", 10.0, 10.5, 11.5, 11.6, 101)], LIMITS)
    assert s["ttft_s"]["n"] == 1
    assert s["window_s"] == pytest.approx(1.6)


@pytest.mark.parametrize(("q", "want"), [(0, 1.0), (50, 2.5), (95, 3.85), (100, 4.0)])
def test_percentile_is_linear_interpolation(q, want):
    assert percentile([4.0, 1.0, 3.0, 2.0], q) == pytest.approx(want)


def test_percentile_of_nothing_is_none():
    assert percentile([], 95) is None
