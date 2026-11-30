import numpy as np
import pandas as pd
import pytest

from mmm import MMM, geometric_adstock, hill, optimize_budget, weekly_response
from mmm.data import generate


# --- transforms -----------------------------------------------------------

def test_adstock_carries_over():
    out = geometric_adstock([100, 0, 0], decay=0.5)
    assert out.tolist() == [100, 50, 25]


def test_adstock_zero_decay_is_identity():
    x = np.array([3.0, 1.0, 4.0])
    assert np.allclose(geometric_adstock(x, 0.0), x)


def test_hill_half_saturation_point():
    assert hill(np.array([2.0]), half_sat=2.0, slope=1.3)[0] == pytest.approx(0.5)


def test_hill_is_increasing_and_bounded():
    y = hill(np.linspace(0, 50, 100), half_sat=1.0, slope=1.0)
    assert np.all(np.diff(y) > 0) and y.max() < 1 and y.min() == 0


# --- model ----------------------------------------------------------------

@pytest.fixture(scope="module")
def fitted():
    df, truth = generate(seed=11)
    chs = list(truth["channels"])
    m = MMM(channels=chs, controls=["promo", "holiday"], maxiter=25).fit(df)
    return m, df, truth


def test_model_predicts_unseen_weeks(fitted):
    m, _, _ = fitted
    assert m.fit_stats()["mape_holdout"] < 0.05


def test_contributions_add_up_to_prediction(fitted):
    m, df, _ = fitted
    c = m.contributions()
    assert np.allclose(c.drop(columns=["week"]).sum(axis=1), m.predict())


def test_media_contributions_are_non_negative(fitted):
    m, _, _ = fitted
    c = m.contributions()
    assert (c[m.channels] >= -1e-9).all().all()


def test_marginal_roas_below_average_roas(fitted):
    # Diminishing returns: the next dollar earns less than the average dollar
    m, _, _ = fitted
    s = m.channel_summary()
    active = s[s["roas"] > 0.05]
    assert (active["mroas"] <= active["roas"] * 1.05).all()


def test_bootstrap_ranges_are_ordered(fitted):
    m, _, _ = fitted
    b = m.bootstrap_roas(n_boot=50)
    assert (b["roas_p10"] <= b["roas_median"]).all() and (b["roas_median"] <= b["roas_p90"]).all()


def test_calibration_pulls_roas_toward_lift_test():
    df, truth = generate(seed=23)
    chs = list(truth["channels"])
    true_yt = truth["channels"]["youtube"]["roas"]
    plain = MMM(channels=chs, controls=["promo", "holiday"], maxiter=25).fit(df)
    cal = MMM(channels=chs, controls=["promo", "holiday"], maxiter=25,
              calibration={"youtube": true_yt}).fit(df)
    err_plain = abs(plain.channel_summary().loc["youtube", "roas"] - true_yt)
    err_cal = abs(cal.channel_summary().loc["youtube", "roas"] - true_yt)
    assert err_cal <= err_plain + 0.05


def test_unknown_calibration_channel_raises():
    df, truth = generate(seed=11, weeks=60)
    with pytest.raises(ValueError):
        MMM(channels=list(truth["channels"]), calibration={"tiktok": 2.0}, maxiter=2,
            holdout_weeks=10).fit(df)


# --- optimizer ------------------------------------------------------------

def test_optimizer_keeps_budget_and_does_not_lose_sales(fitted):
    m, df, _ = fitted
    current = {c: float(df[c].tail(13).mean()) for c in m.channels}
    plan = optimize_budget(m, current)
    assert plan["optimal_weekly_spend"].sum() == pytest.approx(sum(current.values()), rel=1e-6)
    assert plan.attrs["lift_pct"] >= -1e-6
    for c in m.channels:
        assert 0.5 * current[c] - 1e-6 <= plan.loc[c, "optimal_weekly_spend"] <= 1.5 * current[c] + 1e-6


def test_optimizer_rejects_impossible_budget(fitted):
    m, df, _ = fitted
    current = {c: float(df[c].tail(13).mean()) for c in m.channels}
    with pytest.raises(ValueError):
        optimize_budget(m, current, total=sum(current.values()) * 3)


def test_response_curve_increases_with_spend(fitted):
    m, _, _ = fitted
    y = weekly_response(m, "search", np.array([1000, 5000, 20000]))
    assert y[0] < y[1] < y[2]
