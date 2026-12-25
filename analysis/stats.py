"""Paired accuracy test used in the paper (exact two-sided McNemar).

Adapted from humble-rlm/eval/stats.py (mcnemar_exact).
"""

from __future__ import annotations

from typing import Sequence

from scipy import stats


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict:
    """Exact McNemar test on paired binary outcomes.

    only_a counts questions where a is correct and b is wrong; only_b is the reverse.
    p_value is a two-sided binomial test on the discordant pairs.
    """
    a = [bool(x) for x in a_correct]
    b = [bool(x) for x in b_correct]
    if len(a) != len(b):
        raise ValueError("paired outcomes must have equal length")
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    n = only_a + only_b
    p = 1.0 if n == 0 else float(stats.binomtest(only_a, n, 0.5).pvalue)
    return {"only_a": only_a, "only_b": only_b, "p_value": p}
