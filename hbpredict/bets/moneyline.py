"""Moneyline: who wins the game. Chance that the HOME team wins (ties left out)."""
import numpy as np

NAME = "moneyline"
LABEL = "Moneyline (who wins)"
KIND = "game"

# Always in the model: the betting line. The backtest checks what else adds to it.
# Confidence levels for a pick: medium at the first chance, high at the second.
LEVELS = (0.60, 0.70)

BASE = ["line"]

USES = [
    "line", "spread_size", "elo", "home_field",
    "form_margin3", "form_margin8", "form_win5", "season_margin", "offense5", "defense5", "streak",
    "h2h_wins", "h2h_margin",
    "rest", "home_off_bye", "away_off_bye", "short_week", "division", "playoff", "late_season",
    "primetime", "travel", "west_early", "altitude",
    "dome", "grass", "temp", "cold", "wind", "windy", "rain", "rainy",
    "ref_home", "ref_team",
    "qb_change", "qb_experience", "coach_tenure",
]

# Variables that come from the betting market (left out of the "AI on its own" model).
MARKET = ["line", "spread_size"]


def target(ctx):
    """1 = home won, 0 = away won; ties and unplayed games are not scored."""
    y = ctx.home_win
    ok = ctx.played & y.isin([0.0, 1.0])
    return y.where(ok), ok


def describe(p_home, row):
    side = "home" if p_home >= 0.5 else "away"
    return side, float(max(p_home, 1 - p_home))
