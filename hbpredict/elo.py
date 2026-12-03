"""Elo ratings for NFL teams, run one game at a time in kickoff order.

Each game's win chance is taken *before* the game, from ratings built only on
earlier games, so every number in the backtest is one the model could have
published that week. Close to the well-known FiveThirtyEight NFL Elo:
margin-of-victory weighting, a third of each rating pulled back to average
between seasons, and a home edge. The home edge isn't fixed: it's re-measured
before each season from the average home margin of the four seasons before,
because home field has shrunk a lot since 1999.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

MEAN = 1505.0
ELO_PER_POINT = 25.0  # 25 Elo points ~ 1 point on the scoreboard


@dataclass(frozen=True)
class EloParams:
    k: float = 20.0
    revert: float = 1 / 3          # share pulled back to the mean each new season
    hfa_window: int = 4            # seasons used to measure home edge
    hfa_default_pts: float = 2.5   # before there is enough history
    rest_pts_per_day: float = 0.0  # extra edge per day of rest advantage (capped at 7)
    playoff_mult: float = 1.2      # playoff gaps count a bit more (favorites win more)


def win_prob(diff: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def mov_mult(margin: float, winner_diff: float) -> float:
    """Bigger wins move ratings more, but less so when the favorite was expected to win big."""
    return math.log(abs(margin) + 1.0) * (2.2 / (winner_diff * 0.001 + 2.2))


def home_edge_by_season(g: pd.DataFrame, p: EloParams) -> dict[int, float]:
    """Home edge in points for each season, from earlier seasons only."""
    played = g[g.played & ~g.neutral]
    by = played.groupby("season").margin.mean()
    out = {}
    for s in sorted(g.season.unique()):
        prev = by[(by.index < s) & (by.index >= s - p.hfa_window)]
        out[int(s)] = float(prev.mean()) if len(prev) >= 2 else p.hfa_default_pts
    return out


def run(g: pd.DataFrame, p: EloParams = EloParams()):
    """Walk through every game. Returns (pre-game columns, final ratings, season of ratings)."""
    ratings: dict[str, float] = {}
    season_of = None
    hfa = home_edge_by_season(g, p)
    n = len(g)
    elo_home = np.empty(n)
    elo_away = np.empty(n)
    diff_out = np.empty(n)
    prob = np.empty(n)
    for i, row in enumerate(g.itertuples(index=False)):
        if row.season != season_of:
            if season_of is not None:
                ratings = {t: r * (1 - p.revert) + MEAN * p.revert for t, r in ratings.items()}
            season_of = row.season
        h = ratings.get(row.home, MEAN)
        a = ratings.get(row.away, MEAN)
        edge = 0.0 if row.neutral else hfa[int(row.season)] * ELO_PER_POINT
        rest = (row.home_rest or 7) - (row.away_rest or 7)
        if p.rest_pts_per_day and not math.isnan(rest):
            edge += max(-7, min(7, rest)) * p.rest_pts_per_day * ELO_PER_POINT
        diff = h - a + edge
        if row.playoff:
            diff *= p.playoff_mult
        elo_home[i], elo_away[i], diff_out[i] = h, a, diff
        prob[i] = win_prob(diff)
        if row.played:
            actual = row.home_win
            margin = row.margin
            winner_diff = diff if margin > 0 else -diff
            mult = mov_mult(margin, winner_diff) if margin != 0 else 1.0
            shift = p.k * mult * (actual - prob[i])
            ratings[row.home] = h + shift
            ratings[row.away] = a - shift
    cols = pd.DataFrame({
        "elo_home": elo_home, "elo_away": elo_away,
        "elo_diff": diff_out, "elo_prob": prob,
        "elo_margin": diff_out / ELO_PER_POINT,
    }, index=g.index)
    return cols, ratings, season_of
