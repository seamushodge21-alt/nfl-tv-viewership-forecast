"""Forecast TV viewership for nationally televised NFL games, with a walk-forward backtest.

Run:  python src/forecast.py

Everything a feature uses is knowable *before* the season's games are played
(Vegas lines, records entering the week, schedule slot, network, and history from
PRIOR seasons only). Each test season is predicted by a model trained only on
earlier seasons, the same way a forecast would be built for ad planning.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "national_games.csv"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"

TEST_SEASONS = [2019, 2020, 2021]
FIRST_TRAIN_SEASON = 2017  # 2016 is used only as history for the "team draw" features


# ---------------------------------------------------------------- features
def slot_type(r: pd.Series) -> str:
    label = str(r.source_game_label)
    if "London" in label or r.slot == "London":
        return "London"
    if r.slot == "Special":
        if r.weekday == "Thursday":
            return "Thanksgiving"
        return "Sat_or_holiday"
    return r.slot  # SNF, MNF, TNF, Kickoff


def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["slot_type"] = df.apply(slot_type, axis=1)
    # Relocated franchises keep their history (OAK->LV in 2020, SD->LAC in 2017)
    for side in ("home_team", "away_team"):
        df[side] = df[side].replace({"OAK": "LV", "SD": "LAC"})
    df["log_viewers"] = np.log(df["viewers_m"])
    # Win % entering the game, shrunk toward .500 early in the season
    for s in ("home", "away"):
        df[f"{s}_wpct"] = (df[f"{s}_wins_before"] + 2) / (df[f"{s}_games_before"] + 4)
    df["wpct_sum"] = df.home_wpct + df.away_wpct
    df["wpct_min"] = df[["home_wpct", "away_wpct"]].min(axis=1)
    df["abs_spread"] = df.spread_line.abs()
    df["late_season"] = (df.week >= 13).astype(int)
    df["christmas"] = df.gameday.astype(str).str.endswith("12-25").astype(int)
    return df


def add_history_features(df: pd.DataFrame, season: int) -> pd.DataFrame:
    """Features for `season` that use only seasons < `season`.

    slot_level_prev : mean log-viewers for the same slot type in the previous season
                      (the "last year's average" a planner would start from)
    team_draw       : how much more/less a team's national games drew than their slot
                      average in prior seasons (shrunk toward 0 for small samples),
                      summed over the two teams. This is the 'Cowboys effect'.
    """
    hist = df[df.season < season].copy()
    cur = df[df.season == season].copy()

    last = hist[hist.season == season - 1]
    slot_prev = last.groupby("slot_type").log_viewers.mean()
    overall_prev = last.log_viewers.mean()
    cur["slot_level_prev"] = cur.slot_type.map(slot_prev).fillna(overall_prev)

    # Residual of each historical game vs its own season-slot average
    hist["resid"] = hist.log_viewers - hist.groupby(["season", "slot_type"]).log_viewers.transform("mean")
    # Exponential decay so recent seasons count more
    hist["w"] = 0.7 ** (season - 1 - hist.season)
    long = pd.concat(
        [hist[["home_team", "resid", "w"]].rename(columns={"home_team": "team"}),
         hist[["away_team", "resid", "w"]].rename(columns={"away_team": "team"})]
    )
    long["wr"] = long.resid * long.w
    agg = long.groupby("team").agg(wr=("wr", "sum"), w=("w", "sum"))
    k = 3.0  # shrinkage: a team needs a few national games before we trust its effect
    team_effect = agg.wr / (agg.w + k)
    cur["home_draw"] = cur.home_team.map(team_effect).fillna(0.0)
    cur["away_draw"] = cur.away_team.map(team_effect).fillna(0.0)
    cur["team_draw"] = cur.home_draw + cur.away_draw
    return cur, team_effect


SLOTS = ["SNF", "MNF", "TNF", "Kickoff", "Thanksgiving", "Sat_or_holiday", "London"]
NETS = ["broadcast", "cable_espn", "nfl_network_only"]
NUMERIC = ["slot_level_prev", "team_draw", "wpct_sum", "wpct_min", "abs_spread",
           "total_line", "div_game", "week", "late_season", "christmas"]


def design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df[NUMERIC].astype(float).copy()
    for s in SLOTS:
        X[f"slot_{s}"] = (df.slot_type == s).astype(float)
    for n in NETS:
        X[f"net_{n}"] = (df.network_group == n).astype(float)
    return X


# ---------------------------------------------------------------- metrics
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    return {
        "MAE_millions": float(np.mean(np.abs(err))),
        "MAPE_pct": float(np.mean(np.abs(err) / y_true) * 100),
        "bias_millions": float(np.mean(err)),
    }


# ---------------------------------------------------------------- main
def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    raw = add_base_features(pd.read_csv(DATA))

    # Build history-aware features season by season (no peeking forward)
    frames, team_effects = [], {}
    for s in range(FIRST_TRAIN_SEASON, 2022):
        cur, te = add_history_features(raw, s)
        frames.append(cur)
        team_effects[s] = te
    df = pd.concat(frames, ignore_index=True)

    results, preds = [], []
    for test in TEST_SEASONS:
        tr = df[df.season < test]
        te = df[df.season == test].copy()
        Xtr, Xte = design_matrix(tr), design_matrix(te)

        # Baseline: last season's average audience for this slot type
        te["pred_baseline"] = np.exp(te.slot_level_prev)

        ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
        ridge.fit(Xtr, tr.log_viewers)
        te["pred_ridge"] = np.exp(ridge.predict(Xte))

        gbm = GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05,
                                        subsample=0.8, random_state=0)
        gbm.fit(Xtr, tr.log_viewers)
        te["pred_gbm"] = np.exp(gbm.predict(Xte))
        te["pred_ensemble"] = np.sqrt(te.pred_ridge * te.pred_gbm)

        for name in ["baseline", "ridge", "gbm", "ensemble"]:
            m = metrics(te.viewers_m.values, te[f"pred_{name}"].values)
            results.append({"test_season": test, "model": name, "n_games": len(te), **m})
        preds.append(te)

    res = pd.DataFrame(results)
    preds = pd.concat(preds, ignore_index=True)

    # ---- Prediction intervals: empirical log-residual quantiles from EARLIER folds
    # For 2021 we use residuals from the 2019 and 2020 folds, then check coverage on 2021.
    preds["log_resid"] = np.log(preds.viewers_m) - np.log(preds.pred_ensemble)
    calib = preds[preds.season < 2021].log_resid
    q10, q90 = np.quantile(calib, [0.10, 0.90])
    p21 = preds[preds.season == 2021].copy()
    p21["p10"] = p21.pred_ensemble * np.exp(q10)
    p21["p90"] = p21.pred_ensemble * np.exp(q90)
    coverage = float(((p21.viewers_m >= p21.p10) & (p21.viewers_m <= p21.p90)).mean())

    # ---- Final model coefficients (trained on 2017-2020) for interpretation
    tr = df[df.season < 2021]
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    ridge.fit(design_matrix(tr), tr.log_viewers)
    coefs = pd.Series(ridge[-1].coef_, index=design_matrix(tr).columns).sort_values()

    # ---- Save outputs
    res.round(3).to_csv(REPORTS / "backtest_metrics.csv", index=False)
    cols = ["season", "week", "gameday", "slot_type", "network", "away_team", "home_team",
            "viewers_m", "pred_baseline", "pred_ridge", "pred_gbm", "pred_ensemble"]
    preds[cols].round(3).to_csv(REPORTS / "backtest_predictions.csv", index=False)
    p21[cols + ["p10", "p90"]].round(3).to_csv(REPORTS / "forecast_2021_with_intervals.csv", index=False)
    summary = {
        "interval_log_q10": float(q10), "interval_log_q90": float(q90),
        "p10_p90_coverage_2021": coverage,
        "ridge_alpha": float(ridge[-1].alpha_),
        "standardized_ridge_coefficients": coefs.round(4).to_dict(),
        "team_draw_entering_2021_top5": team_effects[2021].sort_values(ascending=False).head(5).round(3).to_dict(),
        "team_draw_entering_2021_bottom5": team_effects[2021].sort_values().head(5).round(3).to_dict(),
    }
    (REPORTS / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---- Figures
    pivot = res.pivot(index="test_season", columns="model", values="MAPE_pct")[
        ["baseline", "ridge", "gbm", "ensemble"]]
    ax = pivot.plot(kind="bar", figsize=(7, 4), rot=0, color=["#9e9e9e", "#4c78a8", "#f58518", "#54a24b"])
    ax.set_ylabel("MAPE (%)  lower is better")
    ax.set_xlabel("Held-out season")
    ax.set_title("Walk-forward backtest: forecast error by season")
    plt.tight_layout(); plt.savefig(FIGS / "backtest_mape.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(6, 6))
    colors = {"SNF": "#4c78a8", "MNF": "#e45756", "TNF": "#f58518", "Thanksgiving": "#54a24b",
              "Kickoff": "#b279a2", "Sat_or_holiday": "#9d755d", "London": "#bab0ac"}
    for st, g in p21.groupby("slot_type"):
        ax.errorbar(g.pred_ensemble, g.viewers_m,
                    xerr=[g.pred_ensemble - g.p10, g.p90 - g.pred_ensemble],
                    fmt="o", alpha=0.7, label=st, color=colors.get(st), elinewidth=0.6)
    lim = [0, max(p21.viewers_m.max(), p21.p90.max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Forecast (millions), with P10-P90 range")
    ax.set_ylabel("Actual viewers (millions)")
    ax.set_title("2021 season: forecast vs. actual")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(FIGS / "forecast_vs_actual_2021.png", dpi=150); plt.close()

    ax = coefs.plot(kind="barh", figsize=(7, 6), color=["#e45756" if c < 0 else "#4c78a8" for c in coefs])
    ax.set_title("What moves viewership? (ridge coefficients, standardized, log scale)")
    plt.tight_layout(); plt.savefig(FIGS / "ridge_coefficients.png", dpi=150); plt.close()

    print(res.round(2).to_string(index=False))
    print(f"\nP10-P90 interval coverage on 2021: {coverage:.0%} (target 80%)")
    print("\nTop team-draw effects entering 2021:", summary["team_draw_entering_2021_top5"])


if __name__ == "__main__":
    main()
