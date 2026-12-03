"""Team-total props: does a TEAM score more than its implied points?

Implied points come from the two lines: total/2 plus or minus half the spread.
(Player props need player stats, which this version doesn't load yet.)
"""
import numpy as np
import pandas as pd

NAME = "props"
LABEL = "Team total points (prop)"
KIND = "side"

# Confidence levels for a pick: medium at the first chance, high at the second.
LEVELS = (0.53, 0.56)

BASE = []

USES = [
    "side_implied", "side_off5", "side_opp_def5", "side_is_home", "side_rest",
    "side_qb_new", "side_opp_qb_new", "side_h2h_pts", "side_elo",
    "side_wind", "side_rain", "side_cold", "side_dome",
]
MARKET = ["side_implied"]


def target_sides(ctx, rows):
    """rows: side_matrix output (two rows per game)."""
    g = ctx.loc[rows.game_row]
    pts = np.where(rows.side.eq("home"), g.home_score, g.away_score)
    implied = np.where(rows.side.eq("home"), g.implied_home, g.implied_away)
    vs = pd.Series(pts - implied, index=rows.index)
    ok = pd.Series(g.played.to_numpy() & np.isfinite(implied), index=rows.index) & (vs != 0)
    return (vs > 0).astype(float).where(ok), ok


def describe(p_over, row):
    side = "over" if p_over >= 0.5 else "under"
    return side, float(max(p_over, 1 - p_over))
