"""Marketing Mix Model.

sales_t = intercept + trend + seasonality + controls
          + sum over channels of  beta_c * hill( adstock(spend_c, decay_c) / mean, half_sat_c, slope_c )
          + noise

Fitting has two levels:
  1. Outer: search each channel's (decay, half_sat, slope) with differential evolution.
  2. Inner: given those, the model is linear, so solve for betas with bounded ridge
     regression (media betas >= 0: spending money can't reduce sales).

The search minimizes prediction error on a held-out final stretch of weeks, so the
hyperparameters are chosen for how well they predict, not just how well they fit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, lsq_linear

from .transforms import geometric_adstock, hill

BOUNDS = {"decay": (0.0, 0.85), "half_sat": (0.3, 2.5), "slope": (0.6, 2.5)}


@dataclass
class ChannelParams:
    decay: float
    half_sat: float
    slope: float
    beta: float = 0.0
    scale: float = 1.0  # mean adstocked spend, used to normalize


@dataclass
class MMM:
    channels: list[str]
    controls: list[str] = field(default_factory=list)
    target: str = "sales"
    date_col: str = "week"
    ridge: float = 1e-3
    holdout_weeks: int = 26
    seed: int = 0
    maxiter: int = 60
    # Lift-test calibration: {channel: ROAS measured in an experiment}
    calibration: dict[str, float] = field(default_factory=dict)
    calibration_weight: float = 0.05

    params: dict[str, ChannelParams] = field(default_factory=dict, init=False)
    coef_other: dict[str, float] = field(default_factory=dict, init=False)
    _y_scale: float = field(default=1.0, init=False)

    # ---- design matrix --------------------------------------------------

    def _base_features(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        n = len(df)
        t = np.arange(n) / 52.0
        cols = [np.ones(n), t,
                np.sin(2 * np.pi * t), np.cos(2 * np.pi * t),
                np.sin(4 * np.pi * t), np.cos(4 * np.pi * t)]
        names = ["intercept", "trend", "sin1", "cos1", "sin2", "cos2"]
        for c in self.controls:
            cols.append(df[c].to_numpy(dtype=float))
            names.append(c)
        return np.column_stack(cols), names

    def _media_features(self, df: pd.DataFrame, hp: dict[str, tuple[float, float, float]],
                        scales: dict[str, float] | None = None) -> tuple[np.ndarray, dict[str, float]]:
        feats, used_scales = [], {}
        for ch in self.channels:
            decay, half_sat, slope = hp[ch]
            ad = geometric_adstock(df[ch].to_numpy(dtype=float), decay)
            scale = scales[ch] if scales else (ad.mean() if ad.mean() > 0 else 1.0)
            used_scales[ch] = scale
            feats.append(hill(ad / scale, half_sat, slope))
        return np.column_stack(feats), used_scales

    def _solve(self, X_base: np.ndarray, X_media: np.ndarray, y: np.ndarray) -> np.ndarray:
        X = np.hstack([X_base, X_media])
        k_base = X_base.shape[1]
        lower = np.r_[np.full(k_base, -np.inf), np.zeros(X_media.shape[1])]
        upper = np.full(X.shape[1], np.inf)
        # Ridge by augmentation; don't shrink the intercept
        pen = np.sqrt(self.ridge) * np.eye(X.shape[1])
        pen[0, 0] = 0.0
        Xa = np.vstack([X, pen])
        ya = np.r_[y, np.zeros(X.shape[1])]
        return lsq_linear(Xa, ya, bounds=(lower, upper), method="bvls").x

    def _unpack(self, v: np.ndarray) -> dict[str, tuple[float, float, float]]:
        return {ch: tuple(v[3 * i: 3 * i + 3]) for i, ch in enumerate(self.channels)}

    # ---- fitting --------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "MMM":
        df = df.reset_index(drop=True)
        y_raw = df[self.target].to_numpy(dtype=float)
        self._y_scale = float(y_raw.mean())
        y = y_raw / self._y_scale
        X_base, base_names = self._base_features(df)
        n_train = len(df) - self.holdout_weeks
        spend_train = {ch: float(df[ch].iloc[:n_train].sum()) for ch in self.channels}
        unknown = set(self.calibration) - set(self.channels)
        if unknown:
            raise ValueError(f"Calibration channels not in model: {unknown}")

        def objective(v):
            hp = self._unpack(v)
            X_media, _ = self._media_features(df, hp)
            coef = self._solve(X_base[:n_train], X_media[:n_train], y[:n_train])
            pred = np.hstack([X_base, X_media]) @ coef
            err = pred[n_train:] - y[n_train:]
            fit_err = pred[:n_train] - y[:n_train]
            # Mostly out-of-sample error, with a little in-sample error for stability
            score = float(np.sqrt(np.mean(err ** 2)) + 0.3 * np.sqrt(np.mean(fit_err ** 2)))
            if self.calibration:
                # Penalize settings whose implied ROAS disagrees with lift tests
                k = X_base.shape[1]
                gaps = []
                for ch, test_roas in self.calibration.items():
                    i = self.channels.index(ch)
                    roas = coef[k + i] * self._y_scale * X_media[:n_train, i].sum() / spend_train[ch]
                    gaps.append(abs(roas - test_roas) / test_roas)
                score += self.calibration_weight * float(np.mean(gaps))
            return score

        bounds = [BOUNDS["decay"], BOUNDS["half_sat"], BOUNDS["slope"]] * len(self.channels)
        res = differential_evolution(objective, bounds, seed=self.seed, maxiter=self.maxiter,
                                     popsize=12, tol=1e-6, polish=False)
        hp = self._unpack(res.x)

        # Refit betas on ALL data with the chosen hyperparameters
        X_media, scales = self._media_features(df, hp)
        coef = self._solve(X_base, X_media, y)
        k = X_base.shape[1]
        self.coef_other = {name: float(c * self._y_scale) for name, c in zip(base_names, coef[:k])}
        self.params = {
            ch: ChannelParams(decay=hp[ch][0], half_sat=hp[ch][1], slope=hp[ch][2],
                              beta=float(coef[k + i] * self._y_scale), scale=scales[ch])
            for i, ch in enumerate(self.channels)
        }
        self._df = df
        self._X_base = X_base
        self._hp = hp
        return self

    # ---- outputs --------------------------------------------------------

    def contributions(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Weekly sales attributed to base and to each channel."""
        df = self._df if df is None else df.reset_index(drop=True)
        X_base, names = self._base_features(df)
        base = X_base @ np.array([self.coef_other[n] for n in names])
        out = pd.DataFrame({self.date_col: df[self.date_col], "base": base})
        for ch, p in self.params.items():
            ad = geometric_adstock(df[ch].to_numpy(dtype=float), p.decay)
            out[ch] = p.beta * hill(ad / p.scale, p.half_sat, p.slope)
        return out

    def predict(self, df: pd.DataFrame | None = None) -> np.ndarray:
        c = self.contributions(df)
        return c.drop(columns=[self.date_col]).sum(axis=1).to_numpy()

    def fit_stats(self) -> dict:
        y = self._df[self.target].to_numpy(dtype=float)
        pred = self.predict()
        n_train = len(y) - self.holdout_weeks
        def mape(a, p): return float(np.mean(np.abs(p - a) / a))
        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return {"r2": float(1 - ss_res / ss_tot),
                "mape_train": mape(y[:n_train], pred[:n_train]),
                "mape_holdout": mape(y[n_train:], pred[n_train:])}

    def channel_summary(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Spend, attributed sales, ROAS and marginal ROAS per channel."""
        df = self._df if df is None else df
        contrib = self.contributions(df)
        rows = []
        total_media = sum(contrib[ch].sum() for ch in self.channels)
        for ch, p in self.params.items():
            spend = df[ch].sum()
            sales = contrib[ch].sum()
            rows.append({
                "channel": ch, "spend": spend, "attributed_sales": sales,
                "share_of_media_sales": sales / total_media if total_media else 0.0,
                "roas": sales / spend if spend else np.nan,
                "mroas": self.marginal_roas(ch, df),
                "decay": p.decay, "half_sat": p.half_sat, "slope": p.slope,
            })
        return pd.DataFrame(rows).set_index("channel")

    def marginal_roas(self, channel: str, df: pd.DataFrame | None = None, bump: float = 0.01) -> float:
        """Extra sales per extra $1 if this channel's spend rose 1% every week."""
        df = (self._df if df is None else df).copy()
        before = self.contributions(df)[channel].sum()
        extra = df[channel].sum() * bump
        df[channel] = df[channel] * (1 + bump)
        after = self.contributions(df)[channel].sum()
        return float((after - before) / extra) if extra else np.nan

    # ---- uncertainty ----------------------------------------------------

    def bootstrap_roas(self, n_boot: int = 200, block: int = 8, seed: int = 0) -> pd.DataFrame:
        """ROAS confidence ranges via block bootstrap of residuals.

        Keeps the carryover/saturation shapes fixed and re-estimates the betas on
        resampled data. Blocks of weeks are resampled together to respect the
        week-to-week correlation in sales.
        """
        rng = np.random.default_rng(seed)
        df = self._df
        y = df[self.target].to_numpy(dtype=float)
        pred = self.predict()
        resid = y - pred
        n = len(y)
        X_media, _ = self._media_features(df, self._hp, {c: p.scale for c, p in self.params.items()})
        spend = {ch: df[ch].sum() for ch in self.channels}
        k = self._X_base.shape[1]
        draws = []
        for _ in range(n_boot):
            idx = np.concatenate([np.arange(s, s + block) % n
                                  for s in rng.integers(0, n, size=int(np.ceil(n / block)))])[:n]
            y_b = (pred + resid[idx]) / self._y_scale
            coef = self._solve(self._X_base, X_media, y_b)
            betas = coef[k:] * self._y_scale
            draws.append({ch: betas[i] * X_media[:, i].sum() / spend[ch]
                          for i, ch in enumerate(self.channels)})
        d = pd.DataFrame(draws)
        return pd.DataFrame({"roas_p10": d.quantile(0.10), "roas_median": d.median(),
                             "roas_p90": d.quantile(0.90)})
