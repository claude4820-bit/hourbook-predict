"""Totals: does the game go OVER the total points line? (pushes left out)."""
import numpy as np

NAME = "totals"
LABEL = "Total points (over/under)"
KIND = "game"

# Confidence levels for a pick: medium at the first chance, high at the second.
LEVELS = (0.53, 0.56)

BASE = []

USES = [
    "total_line", "spread_abs", "scoring_vs_total", "over_rate8", "total_beat5", "h2h_total",
    "dome", "grass", "temp", "cold", "wind", "windy", "rain", "rainy",
    "ref_total", "primetime", "division", "playoff", "late_season", "short_week", "altitude",
    "qb_new_any", "offense_sum5", "defense_sum5",
]
MARKET = ["total_line", "spread_abs"]


def target(ctx):
    vs = ctx.points - ctx.total_line
    ok = ctx.played & ctx.total_line.notna() & (vs != 0)
    return (vs > 0).astype(float).where(ok), ok


def describe(p_over, row):
    side = "over" if p_over >= 0.5 else "under"
    return side, float(max(p_over, 1 - p_over))
