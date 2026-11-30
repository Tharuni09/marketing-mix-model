# Marketing Mix Model

[![tests](https://github.com/Tharuni09/marketing-mix-model/actions/workflows/tests.yml/badge.svg)](https://github.com/Tharuni09/marketing-mix-model/actions/workflows/tests.yml)

**A Marketing Mix Model (MMM) built from scratch, plus an experiment showing when you can trust its channel ROAS and when you can't.**

An MMM answers the questions platform dashboards can't: *How much of our sales did each channel actually drive? What's the ROAS of the next dollar? How should we split the budget?* It works from weekly spend and sales, with no cookies or user tracking, so it covers channels that platform attribution handles badly, like Streaming TV and YouTube, and stays reliable as tracking signals erode.

This repo includes:

- **Adstock (carryover)** for each channel: ads keep working after the week they run
- **Hill saturation**: diminishing returns as spend increases
- **ROAS, marginal ROAS and confidence ranges** for each channel
- **Lift-test calibration**: anchor the model to experiment results (conversion lift, brand lift, geo tests)
- **A budget optimizer**: the best split of the same budget, within safe limits
- **A parameter-recovery experiment** that measures how accurate the model actually is

## The key finding

I generated data where the **true** ROAS of every channel is known, fit the model blind, and measured how close it got. Averaged across four datasets:

![Calibration results](docs/calibration_results.png)

| Scenario | ROAS error, all channels | ROAS error, channels *not* tested | Error predicting unseen weeks |
|---|---|---|---|
| MMM alone | 40% | 40% | 1.0% |
| + 2 lift tests (YouTube, Streaming TV) | 23% | 35% | 1.1% |
| + 3 lift tests (+ Social) | **14%** | **27%** | 1.1% |

**What this shows:**

1. **Accurate prediction ≠ accurate attribution.** The uncalibrated model predicts sales on weeks it never saw within about 1%, yet its channel ROAS is off by 40%. Many different splits of credit explain total sales equally well. A model can look great on fit metrics and still give wrong ROAS.
2. **Lift tests fix it, including for channels that weren't tested.** Anchoring just 2–3 channels to experiment results reduced error across the whole model. Once some channels are pinned down, there's less room for the untested ones to absorb credit they didn't earn.
3. **Lift tests are measured with error too.** Each simulated test was off by about 10%, and calibration still helped a lot.

Practical takeaway: **an MMM without experiments is a hypothesis, and an MMM calibrated with lift tests is something you can make budget decisions on.**

## Demo

```
$ mmm demo --lift-tests --out docs/demo

Model fit: R² 0.96 | error on training weeks 1.5% | error on 26 unseen weeks 1.4%
Calibrated with lift tests: youtube=2.30, streaming_tv=0.96, social=2.09

channel              spend  sales driven   ROAS     80% range   mROAS  carryover  true ROAS
search          $1,872,000    $6,699,910   3.58     3.34–3.82    1.74       0.06       3.10
social          $1,404,000    $2,823,602   2.01     1.66–2.43    0.84       0.23       2.02
youtube         $1,092,000    $2,440,373   2.23     2.04–2.44    0.65       0.40       2.23
streaming_tv    $2,340,000    $2,260,589   0.97     0.87–1.06    0.89       0.66       0.89
retail_media      $936,000    $1,380,143   1.47     1.13–1.83    0.92       0.02       2.78

Budget optimizer — same total weekly budget ($48,689), each channel kept within ±50% of today

channel          today/wk  optimal/wk   change
search            $15,105     $18,787     +24%
social             $8,511      $7,627     -10%
youtube            $2,186      $3,279     +50%
streaming_tv      $16,245     $13,126     -19%
retail_media       $6,642      $5,871     -12%

Expected lift in media-driven sales: +4.1% ($4,312 more per week, same budget)
```

**Reading this honestly:**
- The calibrated channels (Social, YouTube, Streaming TV) land very close to the truth. Carryover is also recovered in the right order: Streaming TV has the longest carryover and Search the shortest, as expected.
- **Retail Media is underestimated (1.47 vs. a true 2.78), and its 80% range misses the truth.** It's the smallest, noisiest channel and wasn't lift-tested. The confidence ranges also understate uncertainty, because they hold carryover and saturation fixed (see Limitations). The optimizer cuts Retail Media based on that underestimate, which would be the wrong call. **This is exactly how the model tells you where to run your next lift test.**
- **mROAS (marginal ROAS)** is what budget decisions should use. Every channel's next dollar earns less than its average dollar, which is diminishing returns at work.

![Decomposition](docs/demo/decomposition.png)

![Response curves](docs/demo/response_curves.png)

## How it works

```
sales_t = base (intercept + trend + seasonality + promo + holiday)
        + Σ_channels  β_c · Hill( Adstock(spend_c, decay_c) / mean , half_sat_c , slope_c )
        + noise
```

**Two-level fit:**
1. **Outer loop:** differential evolution searches each channel's carryover (`decay`), saturation point (`half_sat`) and curve shape (`slope`). Settings are scored mostly on how well they predict the **last 26 weeks, which are held out**, so they're chosen for prediction rather than curve-fitting.
2. **Inner loop:** once those settings are fixed, the model is linear. Channel effects (`β`) are solved with bounded ridge regression, constrained to be ≥ 0, since spending money can't reduce sales.

**Calibration** adds a penalty when a candidate's implied ROAS disagrees with a lift test (the same idea as Meta Robyn's calibration).

**Confidence ranges** come from a block bootstrap: weekly residuals are resampled in 8-week blocks to respect week-to-week correlation, and the model is refit 300 times.

**The optimizer** uses each channel's steady-state response curve (spend held constant until carryover fully builds up). It maximizes total sales for the same budget, with each channel kept between 50% and 150% of current spend. That limit matters because a model shouldn't be trusted far outside the spend levels it has seen.

## Quick start

```bash
git clone https://github.com/Tharuni09/marketing-mix-model.git
cd marketing-mix-model
pip install -e ".[dev]"

mmm demo --lift-tests --out results/     # synthetic data with a known answer
mmm validate --chart results/calib.png   # rerun the recovery experiment (~1–2 min)
pytest
```

### Your own data

Weekly CSV with one row per week:

| week | sales | search | social | youtube | ... | promo | holiday |
|---|---|---|---|---|---|---|---|
| 2024-01-01 | 351,615 | 20,458 | 25,385 | 12,237 | ... | 0 | 0 |

```bash
mmm fit my_weekly_data.csv \
  --channels search,social,youtube,streaming_tv,retail_media \
  --controls promo,holiday \
  --calibrate youtube=2.3 streaming_tv=0.95 \
  --out results/
```

**Data checklist:** aim for 2+ years of weekly data. Each channel's spend needs to vary independently (flighting, tests, budget changes). Channels that always move together can't be separated by *any* MMM. That showed up in this project's first test run: when Search and Social followed the same seasonal pattern, the model swapped their credit.

## Repo layout

```
src/mmm/
├── transforms.py   # adstock + Hill saturation
├── model.py        # fitting, contributions, ROAS, mROAS, bootstrap, calibration
├── optimize.py     # budget optimizer on response curves
├── validate.py     # parameter-recovery experiment
├── data.py         # synthetic data with known ground truth (no real brand data)
├── charts.py
└── cli.py
tests/              # 14 tests: transforms, model behavior, calibration, optimizer
examples/weekly_data.csv
```

## Limitations

- **Bootstrap ranges are too narrow.** They re-estimate channel effects but keep carryover and saturation fixed. A fully Bayesian model would capture both. (See Roadmap.)
- **Base vs. media can trade off.** If a channel is always heavily saturated, its effect looks nearly constant and can blend into baseline sales. Calibration helps, and so does real spend variation.
- **No interaction effects** (for example, YouTube lifting branded Search). The model treats channels as additive.
- **Synthetic validation only.** The recovery experiment shows the method works when the model's assumptions hold. Real data has messier patterns.

## Roadmap

- [ ] Bayesian version with PyMC so uncertainty covers *all* parameters, with priors from industry benchmarks
- [ ] Channel interaction / halo effects (upper funnel → Search)
- [ ] Geo-level model, using regional variation for stronger identification
- [ ] "Where to test next" report: rank channels by uncertainty × spend
- [ ] Compare results against Google Meridian and Meta Robyn on the same data

## Why I built this

I'm a Senior PPC Specialist working across Google Ads, Microsoft Ads, YouTube, Streaming TV and retail media (Walmart Connect, Ahold Delhaize), with a focus on measurement. Every platform's dashboard claims credit for the same sale, and clients rightly ask which channels are *actually* working. MMM is the industry's answer. Building one from scratch, including testing where it fails, taught me more than using a packaged tool would have. I'm completing an M.S. in Artificial Intelligence, and this project is where that work meets the measurement problems I deal with every day.

Related projects: [Tracking Watchdog](https://github.com/Tharuni09/tracking-watchdog) · [Pacing Forecaster](https://github.com/Tharuni09/pacing-forecaster)

## License

MIT
