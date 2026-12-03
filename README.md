# NFL TV Viewership Forecasting and Ad-Inventory Planning

Forecast how many people will watch a nationally televised NFL game, before the season
starts, and then use those forecasts (and their uncertainty) to decide how much audience a
network can safely promise advertisers.

The data is real: Nielsen audiences for **323 national NFL telecasts from 2016 to 2021**
(Sunday, Monday and Thursday night games, Thanksgiving, season kickoff, Saturday/holiday and London games), joined to
schedule, Vegas lines and team records from nflverse.

![Forecast vs actual, 2021](reports/figures/forecast_vs_actual_2021.png)

## Results

### 1. Forecasting (walk-forward backtest)
Each season is forecast by a model trained **only on earlier seasons**, the way a forecast
would be built for ad planning before the season starts.

| Held-out season | Games | Baseline MAPE | Model MAPE (ensemble) | Model MAE |
|---|---|---|---|---|
| 2019 | 56 | 17.0% | **11.2%** | 1.68M viewers |
| 2020 | 45 | 24.5% | **14.1%** | 1.76M viewers |
| 2021 | 56 | 25.0% | **13.1%** | 2.23M viewers |

*Baseline* = last season's average audience for the same slot (SNF, MNF, TNF, ...), the
simplest forecast a planner could use. The model cuts error by roughly 35 to 50% against it
in every held-out season. Full table: [`reports/backtest_metrics.csv`](reports/backtest_metrics.csv).

**Uncertainty.** P10/P90 ranges come from the model's own errors on the 2019 and 2020
backtests. On 2021, which they never saw, **79% of games landed inside the P10 to P90 range**
(the target is 80%), so the intervals are honestly calibrated.

![Backtest error by season](reports/figures/backtest_mape.png)

### 2. Ad-inventory planning: which forecast should sales plan on?
A network sells audience *guarantees* before the season. Promise too much and it owes
advertisers free "makegood" units when games under-deliver. Promise too little and it sells
the leftover units later at lower prices. A linear program (`src/ad_allocation.py`)
allocates each game's ad units across six advertiser campaigns to maximize revenue,
subject to each campaign's goal, flight weeks and per-game limits. The plan is then
**scored against the audiences that actually happened**.

The games, forecasts and actual audiences are the real 2021 NBC national telecasts (20
games). **The advertisers, prices, units per game and goals are illustrative assumptions**
used only to make the trade-off concrete. They are not real network figures.

| Plan built on | Campaigns that came up short | Impressions short | Revenue earned* |
|---|---|---|---|
| Naive (last year's slot average) | 1 of 6 | 16.5M | $703.7M |
| Model P50 (point forecast) | **5 of 6** | 387.8M | $707.8M |
| Model P30 | 0 of 6 | 0 | $681.7M |
| Model P10 (most conservative) | 0 of 6 | 0 | $652.4M |

\* Guaranteed revenue for impressions actually delivered plus leftover units sold at the lower
price, at the illustrative prices.

![Ad allocation trade-off](reports/figures/ad_allocation_tradeoff.png)

**What this shows:**
- A better point forecast is not enough. Planning on the P50 earns the most on paper but
  misses 5 of 6 guarantees, because a P50 is wrong in the bad direction about half the time
  and the optimizer pushes every campaign right up to its limit.
- Planning on a slightly conservative quantile (P30) delivered every guarantee for about
  4% less revenue. That gap is the price of the insurance, and it is a business decision,
  so the useful output is the whole curve, not a single number.
- In 2021 the model over-forecast Sunday Night Football by about 5% on average while
  under-forecasting Monday night games (see below). Any bias in the slots you sell
  carries straight into makegoods, which is why per-slot bias monitoring matters.

## What drives viewership
Standardized ridge coefficients (log scale) from the model trained on 2017 to 2020:

![Ridge coefficients](reports/figures/ridge_coefficients.png)

- **Network reach and slot matter most.** Broadcast games (NBC/FOX/CBS) draw far more than ESPN, and
  NFL Network-only games draw the least.
- **Slot.** Thanksgiving and Sunday night are the biggest windows; London morning games and
  Saturday games the smallest.
- **Matchup quality.** The weaker team's record entering the game (`wpct_min`) matters more
  than the stronger one's: a game needs *both* teams to be relevant.
- **Team draw.** Teams whose national games historically beat their slot average, estimated
  only from prior seasons and shrunk toward zero for small samples. Entering 2021 the
  biggest draws were Dallas, New England and Kansas City; the smallest were Jacksonville,
  the Jets and Cincinnati.

## Where the model misses (2021)
| Slot | Games | Average error | MAPE |
|---|---|---|---|
| TNF | 14 | -8% | 8.6% |
| SNF | 18 | +5% | 10.7% |
| MNF | 15 | -11% | 11.1% |
| Thanksgiving | 3 | -5% | 27.4% |
| Saturday / holiday | 3 | -31% | 30.9% |

Monday night games beat the forecast across the board in 2021, the season ESPN added the
"ManningCast" alternate telecast and more ABC simulcasts, a structural change that no
amount of historical data could anticipate. The largest single miss was Browns at Packers
on Christmas Day 2021 (28.6M actual vs 13.3M forecast): the model had very few Christmas
games to learn from. Both point to the next improvement: features for distribution
changes (simulcasts, streaming) and holiday effects.

## How it works
```
src/build_dataset.py   clean the viewership tables, keep single-game national telecasts,
                       match each one to its nflverse game, add records entering the week
src/forecast.py        features → ridge + gradient boosting (log viewers) → walk-forward
                       backtest → calibrated P10/P90 → figures
src/ad_allocation.py   linear program (PuLP) that allocates units to campaigns under
                       different forecasts, then scores each plan on actual audiences
```

**Design decisions**
- **No look-ahead.** Every feature is known before the game: Vegas spread and total, both
  teams' records entering the week, slot, network, and history from *prior seasons only*.
  2016 is used purely as history for the first training season.
- **Log target.** Audiences are multiplicative (a great matchup lifts every slot by a
  percentage), so the models predict log viewers.
- **Two simple models, then an ensemble.** Ridge regression is stable and interpretable;
  gradient boosting captures interactions. Their geometric mean was the most consistent
  across seasons.
- **Intervals from real errors.** Instead of assuming a distribution, the P10/P90 come from
  the model's own backtest residuals and are checked on an unseen season.
- **Regional windows excluded.** Sunday afternoon "doubleheader" audiences mix several
  games shown in different regions, so one matchup can't explain the number.

**Limitations.** About 300 games is a small sample; 2020 (pandemic, no fans, an election and
overlapping NBA/MLB postseasons) is unusual; audience measurement changed over these years
(streaming and out-of-home viewing); and the advertiser side of the planning study is
illustrative.

## Run it
```bash
pip install -r requirements.txt
./run_all.sh          # or run the three scripts in src/ in order
```
Outputs go to `reports/` (CSV metrics, predictions, 2021 forecasts with intervals, figures).

## Data sources
- National TV audiences: [Sports Media Watch](https://www.sportsmediawatch.com/nfl-tv-ratings-viewership/) season tables (Nielsen data). See [`data/README.md`](data/README.md).
- Games, lines and results: [nflverse](https://github.com/nflverse/nfldata).

---
Seamus Hodge, Data Science & AI, University of Miami. [LinkedIn](http://www.linkedin.com/in/seamushodge)
