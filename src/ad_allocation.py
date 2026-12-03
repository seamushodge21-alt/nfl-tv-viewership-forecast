"""Turn viewership forecasts into an ad-inventory plan, then score the plan against what
actually happened.

Run (after src/forecast.py):  python src/ad_allocation.py

Question: a network sells audience *guarantees* to advertisers before the season. If it
promises too much, it owes "makegoods" (free units) when games under-deliver. If it
promises too little, it leaves money on the table selling leftover units at lower
last-minute ("scatter") prices. How should the forecast's uncertainty change the plan?

The games, forecasts and actual audiences are the real 2021 NBC national NFL telecasts
from the backtest. **The advertisers, prices, unit counts and goals below are
illustrative assumptions** chosen only to make the trade-off concrete; they are not
NBCUniversal figures.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pulp

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"

# ---- Illustrative market assumptions (NOT real NBCU data) ---------------------------
UNITS_PER_GAME = 50          # sellable 30-second national units per telecast
SCATTER_CPM = 30.0           # $ per 1,000 viewers for units sold close to air
CAMPAIGNS = pd.DataFrame([
    # name,             goal (M impressions), CPM $, first week, last week, max units/game
    ("Auto brand",             2600, 48, 1, 18, 12),
    ("Beer brand",             2400, 45, 1, 18, 12),
    ("Wireless carrier",       1800, 44, 1, 12, 10),
    ("Insurance",              1500, 42, 6, 18, 10),
    ("Streaming launch",       1200, 50, 1, 8, 10),
    ("Holiday retail",         1400, 46, 11, 18, 12),
], columns=["campaign", "goal_m", "cpm", "wk_from", "wk_to", "max_units"])


def solve_plan(games: pd.DataFrame, plan_col: str) -> pd.DataFrame:
    """Linear program: assign units of each game to campaigns, maximizing booked revenue.

    Revenue = guaranteed CPM x impressions credited toward each goal (capped at goal)
            + scatter CPM x impressions of the units left unsold.
    Impressions per unit = the planning forecast for that game (millions of viewers).
    """
    prob = pulp.LpProblem("ad_plan", pulp.LpMaximize)
    g_idx = list(games.index)
    c_idx = list(CAMPAIGNS.index)
    x = {(c, g): pulp.LpVariable(f"x_{c}_{g}", 0, CAMPAIGNS.at[c, "max_units"], cat="Continuous")
         for c in c_idx for g in g_idx
         if CAMPAIGNS.at[c, "wk_from"] <= games.at[g, "week"] <= CAMPAIGNS.at[c, "wk_to"]}
    credited = {c: pulp.LpVariable(f"cred_{c}", 0, CAMPAIGNS.at[c, "goal_m"]) for c in c_idx}
    imp = games[plan_col]

    for c in c_idx:
        prob += credited[c] <= pulp.lpSum(x[c, g] * imp[g] for g in g_idx if (c, g) in x)
        # A guarantee is a promise: the plan must cover the full goal on paper
        prob += pulp.lpSum(x[c, g] * imp[g] for g in g_idx if (c, g) in x) >= CAMPAIGNS.at[c, "goal_m"]
    for g in g_idx:
        prob += pulp.lpSum(x[c, g] for c in c_idx if (c, g) in x) <= UNITS_PER_GAME

    # $ = impressions (M) * 1e6 / 1000 * CPM = impressions(M) * 1000 * CPM
    guaranteed = pulp.lpSum(credited[c] * 1000 * CAMPAIGNS.at[c, "cpm"] for c in c_idx)
    scatter = pulp.lpSum(
        (UNITS_PER_GAME - pulp.lpSum(x[c, g] for c in c_idx if (c, g) in x)) * imp[g] * 1000 * SCATTER_CPM
        for g in g_idx)
    prob += guaranteed + scatter
    status = prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"{plan_col}: solver status {pulp.LpStatus[status]}")
    rows = [(c, g, round(v.value(), 2)) for (c, g), v in x.items() if v.value() and v.value() > 1e-6]
    return pd.DataFrame(rows, columns=["c", "g", "units"])


def evaluate(games: pd.DataFrame, plan: pd.DataFrame, plan_col: str) -> dict:
    """Score a plan using ACTUAL audiences. Shortfalls become makegood liabilities."""
    p = plan.merge(games[["viewers_m", plan_col]], left_on="g", right_index=True)
    p["planned_imp"] = p.units * p[plan_col]
    p["actual_imp"] = p.units * p.viewers_m
    by_c = p.groupby("c")[["planned_imp", "actual_imp"]].sum().join(CAMPAIGNS)
    by_c["shortfall_m"] = (by_c.goal_m - by_c.actual_imp).clip(lower=0)
    by_c["credited_m"] = by_c[["actual_imp", "goal_m"]].min(axis=1)

    units_used = p.groupby("g").units.sum().reindex(games.index, fill_value=0)
    scatter_units = UNITS_PER_GAME - units_used
    scatter_rev = float((scatter_units * games.viewers_m * 1000 * SCATTER_CPM).sum())
    guaranteed_rev = float((by_c.credited_m * 1000 * by_c.cpm).sum())
    # Makegood: the network owes the missing impressions; we value them at the guaranteed CPM
    makegood_cost = float((by_c.shortfall_m * 1000 * by_c.cpm).sum())
    return {
        "plan": plan_col,
        "units_to_guarantees": round(float(units_used.sum()), 1),
        "campaigns_short": int((by_c.shortfall_m > 0).sum()),
        "shortfall_M_impr": round(float(by_c.shortfall_m.sum()), 1),
        "guaranteed_rev_$M": round(guaranteed_rev / 1e6, 2),
        "scatter_rev_$M": round(scatter_rev / 1e6, 2),
        "total_rev_$M": round((guaranteed_rev + scatter_rev) / 1e6, 2),
        "makegood_liability_$M": round(makegood_cost / 1e6, 2),
    }


def main() -> None:
    f = pd.read_csv(REPORTS / "forecast_2021_with_intervals.csv")
    games = f[f.network.str.contains("NBC")].reset_index(drop=True)
    games["naive"] = games.pred_baseline           # last season's slot average
    games["p50"] = games.pred_ensemble             # model point forecast
    games["p10"] = games.p10                       # conservative: 90% chance to beat this
    games["p30"] = games.pred_ensemble * (games.p10 / games.pred_ensemble) ** 0.5  # midway, log scale

    out = []
    for col in ["naive", "p50", "p30", "p10"]:
        plan = solve_plan(games, col)
        out.append(evaluate(games, plan, col))
    res = pd.DataFrame(out)
    res.to_csv(REPORTS / "ad_allocation_results.csv", index=False)

    print(f"{len(games)} NBC national telecasts in 2021, {UNITS_PER_GAME} units each")
    print(res.to_string(index=False))

    labels = ["Naive\n(last yr avg)", "Model\nP50", "Model\nP30", "Model\nP10"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.bar(labels, res["total_rev_$M"], color="#4c78a8")
    lo = res["total_rev_$M"].min()
    a1.set_ylim(lo * 0.95, res["total_rev_$M"].max() * 1.01)
    a1.set_title("Revenue earned, scored on actual audiences")
    a1.set_ylabel("$ millions (illustrative prices)")
    a2.bar(labels, res["shortfall_M_impr"], color="#e45756")
    for k, v in enumerate(res["campaigns_short"]):
        a2.text(k, res["shortfall_M_impr"][k], f"{v} of {len(CAMPAIGNS)}\nshort", ha="center", va="bottom", fontsize=8)
    a2.set_title("Guarantees missed (owed as makegoods)")
    a2.set_ylabel("Impressions short (millions)")
    a2.set_ylim(0, max(res["shortfall_M_impr"].max() * 1.25, 1))
    fig.suptitle("Which forecast should the sales plan be built on? (2021 NBC telecasts)")
    plt.tight_layout(); plt.savefig(FIGS / "ad_allocation_tradeoff.png", dpi=150); plt.close()

if __name__ == "__main__":
    main()
