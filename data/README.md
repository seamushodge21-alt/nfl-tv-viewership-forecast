# Data

## `raw/smw_nfl_viewership_2016_2021.csv`
Per-telecast national TV audiences for NFL games, seasons 2016 to 2021, as published in the
season tables of [Sports Media Watch](https://www.sportsmediawatch.com/nfl-tv-ratings-viewership/)
(the underlying measurement is Nielsen). One row per telecast in the tables, including
regional Sunday windows, playoffs and preseason; `src/build_dataset.py` keeps only
single-game national regular-season telecasts.

Columns are kept exactly as printed (for example `16.905M(17.0M)`, where the number in
parentheses includes streaming). The cleaning script keeps the first, TV-only figure so
seasons stay comparable.

How it was collected: the season pages
(`https://www.sportsmediawatch.com/nfl-tv-ratings-viewership/{season}-season/`) were opened in
a browser and every `<table>` row was read along with the week heading above it. Seasons
from 2022 onward are published as images rather than HTML tables, so they are not included.

Known gaps: 2020 has fewer Monday night rows (45 national games that season versus 56 in
others), and a few late-season Saturday games are labelled "Special" in the source.

All credit for compiling these figures goes to Sports Media Watch. They are included here
only so the analysis is reproducible.

## `raw/nflverse_games.csv`
Schedule, results, Vegas spread and total for every game, from the open
[nflverse `nfldata`](https://github.com/nflverse/nfldata) project.

## `processed/national_games.csv`
Output of `src/build_dataset.py`: 323 national telecasts (2016 to 2021), each matched to its
nflverse game (no unmatched rows), with both teams' records entering the week.
