import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.stats import mcnemar_exact  # noqa: E402


def test_no_discordant_pairs_gives_p_one():
    r = mcnemar_exact([True, False], [True, False])
    assert r == {"only_a": 0, "only_b": 0, "p_value": 1.0}


def test_counts_discordant_pairs():
    r = mcnemar_exact([True, True, False, False], [False, False, True, False])
    assert (r["only_a"], r["only_b"]) == (2, 1)
    assert 0.0 < r["p_value"] <= 1.0
