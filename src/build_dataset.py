"""Build a clean, game-level dataset of nationally televised NFL regular-season games.

Inputs (data/raw/):
  smw_nfl_viewership_2016_2021.csv  Per-telecast TV viewership tables compiled by
                                    Sports Media Watch (Nielsen data), seasons 2016-2021.
  nflverse_games.csv                Game results, Vegas lines and schedule info from
                                    the open nflverse project.

Output (data/processed/):
  national_games.csv                One row per single-game national telecast
                                    (SNF, MNF, TNF, Kickoff, Thanksgiving/Saturday/Christmas
                                    specials, London), joined to pre-game information.

Regional Sunday-afternoon windows (Early/Late doubleheader, Single) are dropped: their
audience is a blend of several regionally distributed games, so a single matchup cannot
explain the number.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

WORD_WEEKS = {
    w: i
    for i, w in enumerate(
        "ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN "
        "FOURTEEN FIFTEEN SIXTEEN SEVENTEEN".split(),
        start=1,
    )
}

NATIONAL_WINDOWS = {"SNF", "MNF", "TNF", "Kickoff", "Special", "London"}

# Sports Media Watch abbreviations -> nflverse abbreviations
TEAM_MAP = {"ARIZ": "ARI", "AZ": "ARI", "LAR": "LA", "WSH": "WAS", "WFT": "WAS"}


def parse_week(section: str) -> float:
    """'Week 12 NFL Ratings' -> 12, 'WEEK TWELVE' -> 12, playoffs/preseason -> NaN."""
    s = section.upper()
    m = re.search(r"WEEK\s+(\d+)", s)
    if m:
        return float(m.group(1))
    m = re.search(r"WEEK\s+([A-Z]+)", s)
    if m and m.group(1) in WORD_WEEKS:
        return float(WORD_WEEKS[m.group(1)])
    return np.nan


def parse_viewers(v: str) -> float:
    """'16.905M(17.0M)' -> 16.905 ; '(11.735M)' -> 11.735 ; returns millions.

    When two numbers are printed, the first is the TV-only figure and the one in
    parentheses includes streaming. We keep the first for consistency across seasons.
    """
    m = re.search(r"([\d.]+)\s*M", str(v))
    return float(m.group(1)) if m else np.nan


def parse_teams(game: str) -> tuple[str, str] | None:
    g = re.sub(r"\(.*?\)", "", game).replace("*", "").strip()
    parts = re.split(r"[-/]", g)
    if len(parts) != 2:
        return None
    a, h = (TEAM_MAP.get(p.strip(), p.strip()) for p in parts)
    return a, h


def network_group(net: str) -> str:
    n = net.upper().replace(" ", "")
    broadcast = any(b in n for b in ("NBC", "FOX", "CBS", "ABC"))
    if "NFLN" in n and not broadcast:
        return "nfl_network_only"
    if broadcast:
        return "broadcast"
    if "ESPN" in n:
        return "cable_espn"
    return "other"


def team_records(games: pd.DataFrame) -> pd.DataFrame:
    """Win % of each team *entering* each week (pre-game information only)."""
    rows = []
    reg = games[games.game_type == "REG"].dropna(subset=["result"])
    for _, g in reg.iterrows():
        hw = 1.0 if g.result > 0 else (0.5 if g.result == 0 else 0.0)
        rows.append((g.season, g.week, g.home_team, hw))
        rows.append((g.season, g.week, g.away_team, 1 - hw))
    r = pd.DataFrame(rows, columns=["season", "week", "team", "win"]).sort_values(
        ["season", "team", "week"]
    )
    grp = r.groupby(["season", "team"])["win"]
    r["wins_before"] = grp.cumsum() - r["win"]
    r["games_before"] = grp.cumcount()
    return r[["season", "week", "team", "wins_before", "games_before"]]


def main() -> pd.DataFrame:
    smw = pd.read_csv(RAW / "smw_nfl_viewership_2016_2021.csv")
    games = pd.read_csv(RAW / "nflverse_games.csv")
    games = games[games.season.between(2016, 2021) & (games.game_type == "REG")]

    smw["slot"] = smw["window"].str.replace("*", "", regex=False).str.strip()
    smw["week"] = smw["section"].map(parse_week)
    smw["viewers_m"] = smw["viewers"].map(parse_viewers)
    df = smw[smw.slot.isin(NATIONAL_WINDOWS) & smw.week.notna()].copy()

    recs = team_records(games)
    out = []
    unmatched = []
    for _, r in df.iterrows():
        teams = parse_teams(r.game)
        if teams is None:
            unmatched.append(r.game)
            continue
        cand = games[(games.season == r.season) & (games.week == r.week)]
        alias = {"OAK": {"OAK", "LV"}, "LV": {"OAK", "LV"}, "LAC": {"LAC", "SD"}, "SD": {"LAC", "SD"}}
        want = [alias.get(t, {t}) for t in teams]
        hit = cand[
            cand.apply(
                lambda g: (g.away_team in want[0] and g.home_team in want[1])
                or (g.away_team in want[1] and g.home_team in want[0]),
                axis=1,
            )
        ]
        if len(hit) != 1:
            unmatched.append(f"{r.season} wk{int(r.week)} {r.game}")
            continue
        g = hit.iloc[0]
        out.append(
            {
                "season": int(r.season),
                "week": int(r.week),
                "gameday": g.gameday,
                "weekday": g.weekday,
                "slot": r.slot,
                "network": r.network,
                "network_group": network_group(r.network),
                "away_team": g.away_team,
                "home_team": g.home_team,
                "spread_line": g.spread_line,
                "total_line": g.total_line,
                "div_game": g.div_game,
                "viewers_m": r.viewers_m,
                "rating": pd.to_numeric(r.rating, errors="coerce"),
                "source_game_label": r.game,
            }
        )
    res = pd.DataFrame(out)

    # Pre-game records for both teams
    for side in ("home", "away"):
        res = res.merge(
            recs.rename(columns={"team": f"{side}_team", "wins_before": f"{side}_wins_before",
                                 "games_before": f"{side}_games_before"}),
            on=["season", "week", f"{side}_team"],
            how="left",
        )
    res = res.dropna(subset=["viewers_m"]).sort_values(["season", "week", "gameday"])
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "national_games.csv", index=False)
    print(f"{len(res)} national telecasts matched; {len(unmatched)} unmatched")
    for u in unmatched:
        print("  unmatched:", u)
    return res


if __name__ == "__main__":
    main()
