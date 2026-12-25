import math

from stopping_signals.signals import (
    distinct_docs_seen, flare_min_prob, is_unknown, ptrue_score, semantic_entropy,
)


def test_ptrue_normalises_over_yes_and_no():
    s = ptrue_score({"Yes": 0.6, "No": 0.2, "Maybe": 0.2}, "Yes", 0.6)
    assert math.isclose(s, 0.75)


def test_ptrue_missing_word_counts_as_zero():
    assert ptrue_score({"Yes": 0.9}, "Yes", 0.9) == 1.0


def test_ptrue_fallback_to_generated_token():
    # neither Yes nor No in top-5: S = p if Yes, 1 - p if No, else 0.5
    assert ptrue_score({"Maybe": 0.9}, "Yes", 0.3) == 0.3
    assert math.isclose(ptrue_score({"Maybe": 0.9}, "No", 0.3), 0.7)
    assert ptrue_score({"Maybe": 0.9}, "Hmm", 0.3) == 0.5


def test_flare_is_minimum_and_empty_is_zero():
    assert flare_min_prob([0.9, 0.4, 0.8]) == 0.4
    assert flare_min_prob([]) == 0.0


def test_unknown_drafts():
    assert is_unknown("UNKNOWN") and is_unknown("unknown.") and is_unknown("  ")
    assert not is_unknown("Paris")


def test_semantic_entropy_discrete_and_weighted():
    disc, w = semantic_entropy([0, 0, 0, 0])
    assert disc == 0.0 and w == 0.0
    disc, _ = semantic_entropy([0, 1])
    assert math.isclose(disc, math.log(2))
    # weighting one cluster heavily lowers weighted entropy below discrete
    disc, w = semantic_entropy([0, 1], weights=[0.99, 0.01])
    assert w < disc


def test_distinct_docs_cumulative():
    assert distinct_docs_seen([["a"], ["a", "b"], ["c"]]) == [1, 2, 3]
