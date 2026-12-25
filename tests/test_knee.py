import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stopping_signals.knee import knee_ratio  # noqa: E402


def test_empty_or_zero_gain_is_undefined():
    assert knee_ratio([]) == (0.0, -1)
    assert knee_ratio([0, 0, 0]) == (0.0, -1)


def test_flat_curve_after_early_gains_gives_high_ratio():
    # gains early, then nothing: strong knee
    rho, i = knee_ratio([1, 2, 3, 3, 3, 3, 3, 3])
    assert rho > 1.0
    assert i == 2


def test_linear_curve_gives_ratio_near_one():
    rho, _ = knee_ratio([1, 2, 3, 4, 5, 6])
    assert 0.5 < rho < 2.0
