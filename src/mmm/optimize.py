"""Budget optimizer: how should a fixed weekly budget be split to maximize sales?

Uses each channel's fitted response curve at steady state (the same spend every
week, so carryover has fully built up). Each channel is kept within a range of its
current spend, because a model shouldn't be trusted far outside the spend levels
it has actually seen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .model import MMM
from .transforms import hill, steady_state_adstock


def weekly_response(model: MMM, channel: str, weekly_spend) -> np.ndarray:
    """Weekly sales a channel drives at a given steady weekly spend."""
    p = model.params[channel]
    ad = steady_state_adstock(weekly_spend, p.decay)
    # p.scale is the mean of historical adstock, which already includes carryover,
    # so steady-state adstock is on the same scale.
    return p.beta * hill(ad / p.scale, p.half_sat, p.slope)


def optimize_budget(model: MMM, current_weekly: dict[str, float], total: float | None = None,
                    min_ratio: float = 0.5, max_ratio: float = 1.5) -> pd.DataFrame:
    """Best split of `total` weekly budget (default: same total as today).

    Each channel can move between min_ratio x and max_ratio x its current spend.
    """
    chs = list(current_weekly)
    cur = np.array([current_weekly[c] for c in chs], dtype=float)
    total = float(cur.sum() if total is None else total)

    def neg_sales(w):
        return -sum(float(weekly_response(model, c, w[i])) for i, c in enumerate(chs))

    bounds = [(min_ratio * c, max_ratio * c) for c in cur]
    lo, hi = sum(b[0] for b in bounds), sum(b[1] for b in bounds)
    if not lo <= total <= hi:
        raise ValueError(f"Budget {total:,.0f} is outside what the channel limits allow "
                         f"({lo:,.0f}–{hi:,.0f}). Widen min_ratio/max_ratio.")
    x0 = cur * total / cur.sum()
    x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
    res = minimize(neg_sales, x0, method="SLSQP", bounds=bounds,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - total}],
                   options={"maxiter": 500, "ftol": 1e-9})
    best = res.x

    rows = []
    for i, c in enumerate(chs):
        s_cur = float(weekly_response(model, c, cur[i]))
        s_new = float(weekly_response(model, c, best[i]))
        rows.append({"channel": c, "current_weekly_spend": cur[i], "optimal_weekly_spend": best[i],
                     "change_pct": best[i] / cur[i] - 1 if cur[i] else np.nan,
                     "current_weekly_sales": s_cur, "optimal_weekly_sales": s_new})
    out = pd.DataFrame(rows).set_index("channel")
    out.attrs["lift_pct"] = out["optimal_weekly_sales"].sum() / out["current_weekly_sales"].sum() - 1
    out.attrs["extra_weekly_sales"] = out["optimal_weekly_sales"].sum() - out["current_weekly_sales"].sum()
    return out
