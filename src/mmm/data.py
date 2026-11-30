"""Synthetic weekly data with a KNOWN true answer.

Real MMM data never tells you the right answer, so the standard way to validate a
model is parameter recovery: generate data from known carryover, saturation and
ROAS, fit the model blind, and check that it gets those values back.

No real brand or client data is used anywhere in this repo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .transforms import geometric_adstock, hill

# Ground truth for the demo brand.
#   spend:     average weekly spend
#   decay:     carryover
#   half_sat:  saturation point, as a multiple of the channel's average adstocked level
#   slope:     curve shape
#   max_sales: weekly sales the channel would drive at full saturation
TRUE_CHANNELS = {
    "search":       dict(spend=12_000, decay=0.10, half_sat=0.8, slope=1.2, max_sales=70_000, flighting="always_on"),
    "social":       dict(spend=9_000,  decay=0.30, half_sat=1.0, slope=1.0, max_sales=38_000, flighting="always_on"),
    "youtube":      dict(spend=7_000,  decay=0.50, half_sat=0.9, slope=1.5, max_sales=34_000, flighting="bursts"),
    "streaming_tv": dict(spend=15_000, decay=0.70, half_sat=1.6, slope=1.8, max_sales=46_000, flighting="flights"),
    "retail_media": dict(spend=6_000,  decay=0.20, half_sat=0.7, slope=1.0, max_sales=30_000, flighting="always_on"),
}
BASE_SALES = 220_000


def _flighting(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n)
    if kind == "always_on":
        # Each always-on channel gets its own budget rhythm (random phase/period)
        # plus independent week-to-week changes. Without this, channels that move
        # together are impossible to separate (multicollinearity) — see README.
        period = rng.uniform(10, 30)
        shape = 1 + 0.35 * np.sin(2 * np.pi * t / period + rng.uniform(0, 2 * np.pi))
        return shape * rng.lognormal(0, 0.5, n)
    if kind == "bursts":
        on = (rng.random(n) < 0.55).astype(float)
        return on * rng.lognormal(0.35, 0.35, n)
    if kind == "flights":  # on for ~6 weeks, off for ~4, like a TV schedule
        on = ((t // 5) % 2 == 0).astype(float)
        return on * rng.lognormal(0.6, 0.25, n)
    raise ValueError(kind)


def generate(weeks: int = 156, seed: int = 7, noise: float = 0.02) -> tuple[pd.DataFrame, dict]:
    """Returns (weekly data, truth). Truth includes each channel's true ROAS."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=weeks, freq="W-MON")
    t = np.arange(weeks)

    df = pd.DataFrame({"week": dates.date})
    seasonality = 0.12 * np.sin(2 * np.pi * t / 52) + 0.05 * np.cos(4 * np.pi * t / 52)
    trend = 0.0008 * t
    promo = (rng.random(weeks) < 0.12).astype(float)
    holiday = np.isin(pd.DatetimeIndex(dates).isocalendar().week.to_numpy(), [47, 48, 51, 52]).astype(float)
    df["promo"] = promo
    df["holiday"] = holiday

    sales = BASE_SALES * (1 + seasonality + trend) + 35_000 * promo + 45_000 * holiday
    truth = {"base_sales": BASE_SALES, "channels": {}}

    for ch, p in TRUE_CHANNELS.items():
        raw = _flighting(p["flighting"], weeks, rng)
        spend = p["spend"] * raw / raw.mean()
        df[ch] = np.round(spend, 2)
        ad = geometric_adstock(spend, p["decay"])
        contrib = p["max_sales"] * hill(ad / ad.mean(), p["half_sat"], p["slope"])
        sales = sales + contrib
        truth["channels"][ch] = {
            "decay": p["decay"], "half_sat": p["half_sat"], "slope": p["slope"],
            "roas": float(contrib.sum() / spend.sum()),
            "contribution": float(contrib.sum()),
        }

    sales = sales * rng.normal(1, noise, weeks)
    df["sales"] = np.round(sales, 2)
    return df, truth
