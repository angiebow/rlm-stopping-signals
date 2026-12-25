"""Knee method as a stopping signal (Cormack & Grossman, technology-assisted review).

Adapted from humble-rlm/src/gate_rlm/stopping.py (knee_ratio). The paper's variant tracks
distinct documents per turn and fires at the first turn T >= 3 where the slope ratio passes
theta; that wrapper is not yet written. See MISSING.md.
"""

from __future__ import annotations

from typing import List, Tuple


def knee_ratio(gains: List[int]) -> Tuple[float, int]:
    """Slope ratio at the knee of a cumulative gain curve.

    ``gains[t]`` is the cumulative count after reading t+1 items. The knee i maximises the
    distance to the line from the origin to the last point; rho = slope before the knee /
    slope after it (+1 smoothing). Returns (rho, knee_index); (0.0, -1) if undefined.
    """
    t = len(gains)
    if t < 2 or gains[-1] == 0:
        return 0.0, -1
    x_t, y_t = float(t), float(gains[-1])
    best_i, best_d = 0, -1.0
    for i in range(t):
        x_i, y_i = float(i + 1), float(gains[i])
        d = abs(y_t * x_i - x_t * y_i)  # proportional to perpendicular distance
        if d > best_d:
            best_i, best_d = i, d
    x_i, y_i = float(best_i + 1), float(gains[best_i])
    slope_before = y_i / x_i
    slope_after = (y_t - y_i + 1.0) / max(1.0, x_t - x_i)
    return slope_before / slope_after, best_i
