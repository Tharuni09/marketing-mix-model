"""Command line interface.

    mmm demo                         # fit on the sample data, print report, save charts
    mmm fit data.csv --channels search,social,youtube --controls promo \
        --calibrate youtube=2.3 --out results/
    mmm validate                     # rerun the parameter-recovery experiment
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from .model import MMM
from .optimize import optimize_budget


def _money(v):
    return f"${v:,.0f}"


def report(model: MMM, df: pd.DataFrame, out_dir: str | None, recent_weeks: int = 13,
           truth: dict | None = None) -> None:
    stats = model.fit_stats()
    print(f"\nModel fit: R² {stats['r2']:.2f} | error on training weeks {stats['mape_train']:.1%} "
          f"| error on {model.holdout_weeks} unseen weeks {stats['mape_holdout']:.1%}")
    if model.calibration:
        cal = ", ".join(f"{c}={v:.2f}" for c, v in model.calibration.items())
        print(f"Calibrated with lift tests: {cal}")

    summ = model.channel_summary()
    boot = model.bootstrap_roas(n_boot=300)
    summ = summ.join(boot)

    print("\nChannel results (full period)\n")
    hdr = f"{'channel':<14}{'spend':>12}{'sales driven':>14}{'ROAS':>7}{'80% range':>14}{'mROAS':>8}{'carryover':>11}"
    if truth:
        hdr += f"{'true ROAS':>11}"
    print(hdr)
    for ch, r in summ.iterrows():
        line = (f"{ch:<14}{_money(r.spend):>12}{_money(r.attributed_sales):>14}{r.roas:>7.2f}"
                f"{f'{r.roas_p10:.2f}–{r.roas_p90:.2f}':>14}{r.mroas:>8.2f}{r.decay:>11.2f}")
        if truth:
            line += f"{truth['channels'][ch]['roas']:>11.2f}"
        print(line)
    print("\nROAS = sales driven per $1. mROAS = sales from the NEXT $1 (what matters for budget moves).")

    current = {ch: float(df[ch].tail(recent_weeks).mean()) for ch in model.channels}
    plan = optimize_budget(model, current)
    print(f"\nBudget optimizer — same total weekly budget ({_money(sum(current.values()))}), "
          f"each channel kept within ±50% of today\n")
    print(f"{'channel':<14}{'today/wk':>11}{'optimal/wk':>12}{'change':>9}")
    for ch, r in plan.iterrows():
        print(f"{ch:<14}{_money(r.current_weekly_spend):>11}{_money(r.optimal_weekly_spend):>12}{r.change_pct:>+9.0%}")
    print(f"\nExpected lift in media-driven sales: {plan.attrs['lift_pct']:+.1%} "
          f"({_money(plan.attrs['extra_weekly_sales'])} more per week, same budget)")

    if out_dir:
        from .charts import decomposition_chart, response_curves_chart
        os.makedirs(out_dir, exist_ok=True)
        summ.to_csv(f"{out_dir}/channel_summary.csv")
        plan.to_csv(f"{out_dir}/budget_plan.csv")
        model.contributions().to_csv(f"{out_dir}/weekly_contributions.csv", index=False)
        decomposition_chart(model, f"{out_dir}/decomposition.png")
        response_curves_chart(model, current, f"{out_dir}/response_curves.png")
        print(f"\nSaved CSVs and charts to {out_dir}/")


def _parse_cal(items):
    cal = {}
    for it in items or []:
        k, v = it.split("=")
        cal[k.strip()] = float(v)
    return cal


def cmd_demo(args) -> int:
    from .data import generate
    df, truth = generate(seed=args.seed)
    chs = list(truth["channels"])
    cal = _parse_cal(args.calibrate)
    if args.lift_tests and not cal:
        # Simulate realistic lift tests: true ROAS measured with ~10% error
        import numpy as np
        rng = np.random.default_rng(1)
        cal = {c: truth["channels"][c]["roas"] * rng.normal(1, 0.10)
               for c in ["youtube", "streaming_tv", "social"]}
    model = MMM(channels=chs, controls=["promo", "holiday"], calibration=cal).fit(df)
    report(model, df, args.out, truth=truth)
    return 0


def cmd_fit(args) -> int:
    df = pd.read_csv(args.data)
    model = MMM(channels=args.channels.split(","),
                controls=[c for c in (args.controls or "").split(",") if c],
                target=args.target, date_col=args.date_col,
                calibration=_parse_cal(args.calibrate),
                holdout_weeks=args.holdout_weeks).fit(df)
    report(model, df, args.out)
    return 0


def cmd_validate(args) -> int:
    from .validate import run
    res = run(maxiter=args.maxiter)
    print("\nParameter recovery — average ROAS error vs. the known truth (4 datasets)\n")
    print(f"{'scenario':<16}{'all channels':>14}{'untested':>11}{'holdout error':>15}")
    for name, r in res.iterrows():
        print(f"{name:<16}{r.all_channels:>14.0%}{r.untested_channels:>11.0%}{r.holdout_mape:>15.1%}")
    if args.chart:
        from .charts import calibration_chart
        calibration_chart(res, args.chart)
        print(f"\nChart saved to {args.chart}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="mmm", description="Marketing Mix Model with lift-test calibration")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="Fit on synthetic data with a known answer")
    d.add_argument("--seed", type=int, default=11)
    d.add_argument("--lift-tests", action="store_true", help="Calibrate with 3 simulated lift tests")
    d.add_argument("--calibrate", nargs="*", help="channel=roas pairs")
    d.add_argument("--out", help="Folder for CSVs and charts")
    d.set_defaults(func=cmd_demo)

    f = sub.add_parser("fit", help="Fit on your own weekly data")
    f.add_argument("data", help="Weekly CSV: date column, target, one spend column per channel")
    f.add_argument("--channels", required=True, help="Comma-separated spend columns")
    f.add_argument("--controls", help="Comma-separated control columns (promo, holiday, price...)")
    f.add_argument("--target", default="sales")
    f.add_argument("--date-col", default="week")
    f.add_argument("--holdout-weeks", type=int, default=26)
    f.add_argument("--calibrate", nargs="*", help="Lift-test ROAS: channel=roas pairs")
    f.add_argument("--out")
    f.set_defaults(func=cmd_fit)

    v = sub.add_parser("validate", help="Rerun the parameter-recovery experiment (~1–2 min)")
    v.add_argument("--maxiter", type=int, default=60)
    v.add_argument("--chart")
    v.set_defaults(func=cmd_validate)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
