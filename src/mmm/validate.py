"""Parameter-recovery experiment: does the model find the true ROAS?

Generates several synthetic datasets with known answers, fits the model blind
under different calibration scenarios, and reports average ROAS error. This is
the experiment behind the results table in the README.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import generate
from .model import MMM

SCENARIOS = {
    "No lift tests": [],
    "2 lift tests": ["youtube", "streaming_tv"],
    "3 lift tests": ["youtube", "streaming_tv", "social"],
}


def run(seeds=(7, 11, 23, 42), test_error: float = 0.10, maxiter: int = 60,
        scenarios: dict | None = None) -> pd.DataFrame:
    """Returns one row per scenario with average errors across seeds.

    test_error: measurement noise on each lift test (0.10 = tests are off by ~10%)
    """
    scenarios = scenarios or SCENARIOS
    rng = np.random.default_rng(1)
    rows = []
    for name, tested in scenarios.items():
        all_err, untested_err, holdout = [], [], []
        for s in seeds:
            df, truth = generate(seed=s)
            chs = list(truth["channels"])
            true_roas = {c: truth["channels"][c]["roas"] for c in chs}
            cal = {c: true_roas[c] * rng.normal(1, test_error) for c in tested}
            m = MMM(channels=chs, controls=["promo", "holiday"], calibration=cal,
                    maxiter=maxiter).fit(df)
            est = m.channel_summary()["roas"]
            errs = {c: abs(est[c] - true_roas[c]) / true_roas[c] for c in chs}
            all_err.append(np.mean(list(errs.values())))
            untested_err.append(np.mean([e for c, e in errs.items() if c not in cal]))
            holdout.append(m.fit_stats()["mape_holdout"])
        rows.append({"scenario": name, "all_channels": np.mean(all_err),
                     "untested_channels": np.mean(untested_err), "holdout_mape": np.mean(holdout)})
    return pd.DataFrame(rows).set_index("scenario")
