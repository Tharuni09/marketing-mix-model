"""Media transformations: carryover (adstock) and diminishing returns (Hill saturation)."""
from __future__ import annotations

import numpy as np


def geometric_adstock(x: np.ndarray, decay: float) -> np.ndarray:
    """Carryover effect: this week's effective media = spend + decay x last week's effective media.

    decay = 0   -> no carryover (effect only in the week of spend)
    decay = 0.7 -> 70% of the effect carries into the next week (common for TV/video)
    """
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    carry = 0.0
    for t, v in enumerate(x):
        carry = v + decay * carry
        out[t] = carry
    return out


def hill(x: np.ndarray, half_sat: float, slope: float) -> np.ndarray:
    """Diminishing returns. Output in [0, 1).

    half_sat: the input level that gives 50% of the maximum effect
    slope:    shape of the curve; <=1 is concave (pure diminishing returns), >1 is S-shaped
    """
    x = np.maximum(np.asarray(x, dtype=float), 0.0)
    xs = np.power(x, slope)
    return xs / (xs + half_sat ** slope)


def steady_state_adstock(weekly_spend: float | np.ndarray, decay: float) -> float | np.ndarray:
    """Adstocked level if the same spend ran every week forever: spend / (1 - decay)."""
    return np.asarray(weekly_spend, dtype=float) / (1.0 - decay)
