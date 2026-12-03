"""Spread: does the HOME team cover? (home margin beats the spread; pushes left out)."""
import numpy as np

NAME = "spread"
LABEL = "Spread (cover)"
KIND = "game"

# Confidence levels for a pick: medium at the first chance, high at the second.
LEVELS = (0.53, 0.56)

BASE = []  # the spread already holds the market's view, so the starting point is a coin flip

USES = [
    "spread_size", "elo_vs_line", "home_field",
    "form_margin3", "form_margin8", "season_margin", "ats_form8", "beat_line5", "streak",
    "h2h_cover", "h2h_margin",
    "rest", "home_off_bye", "away_off_bye", "short_week", "division", "playoff", "late_season",
    "primetime", "travel", "west_early", "altitude",
    "dome", "grass", "cold", "wind", "windy", "rainy",
    "ref_home", "ref_team",
    "qb_change", "qb_experience", "coach_tenure",
]
MARKET = ["spread_size"]


def target(ctx):
    vs = ctx.margin - ctx.spread_line
    ok = ctx.played & ctx.spread_line.notna() & (vs != 0)
    return (vs > 0).astype(float).where(ok), ok


def describe(p_home_cover, row):
    side = "home" if p_home_cover >= 0.5 else "away"
    return side, float(max(p_home_cover, 1 - p_home_cover))
