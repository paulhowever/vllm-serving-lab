"""Lengths are counted by the model's own tokenizer, chat template included."""

import pytest

from vlab.prompts import SETS, ChatTokenizer, build_set, common_prefix_tokens

N = 40


@pytest.fixture(scope="module")
def tok():
    return ChatTokenizer.load()


@pytest.fixture(scope="module")
def sets(tok):
    return {name: build_set(name, N, seed=7, tokenizer=tok) for name in SETS}


@pytest.mark.parametrize(("name", "want"), [("short", 256), ("long_unique", 2048), ("long_shared", 2048)])
def test_exact_length(tok, sets, name, want):
    assert {tok.count_chat(r["body"]["messages"]) for r in sets[name]} == {want}


def test_shared_and_unique_have_equal_token_counts(tok, sets):
    total = {n: sum(tok.count_chat(r["body"]["messages"]) for r in sets[n]) for n in sets}
    assert total["long_shared"] == total["long_unique"]


def test_no_full_request_repeats(sets):
    seen = [str(r["body"]["messages"]) for s in sets.values() for r in s]
    assert len(seen) == len(set(seen)) == 3 * N


def test_shared_prefix_is_long_and_unique_prefix_shares_no_cache_block(tok, sets):
    # The engine reuses whole blocks of 16 tokens, so 15 common tokens are never reused.
    assert common_prefix_tokens(tok, sets["long_shared"]) >= 1800
    assert common_prefix_tokens(tok, sets["long_unique"]) < 16
    assert common_prefix_tokens(tok, sets["short"]) < 16


def test_same_seed_same_requests(tok, sets):
    assert build_set("short", N, seed=7, tokenizer=tok) == sets["short"]
    assert build_set("short", 3, seed=8, tokenizer=tok) != sets["short"][:3]


def test_a_longer_set_starts_with_the_shorter_one(tok, sets):
    """Every load level then sends the same requests, only faster."""
    assert build_set("long_shared", 5, seed=7, tokenizer=tok) == sets["long_shared"][:5]


def test_output_length_is_forced(sets):
    assert {(r["body"]["max_tokens"], r["body"]["ignore_eos"]) for r in sets["short"]} == {(128, True)}
