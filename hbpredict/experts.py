"""THE EXPERTS FILE. Each expert is one idea about football.

Every expert makes its own call on every game it has something to say about:
a chance for each question (who wins, who covers the spread, over or under).
It starts from the betting market and says how far, and which way, its idea
moves the chance. When its idea doesn't apply (the weather expert on a calm
day, the referee expert before the referee is known), it stays quiet and
isn't scored for that game.

The brain (brain.py) keeps a scoreboard of how much each expert beats the
market and trusts the ones that keep doing it.

To add an idea: add an Expert below with status="trial". A trial expert makes
calls and gets scored like the others, but has no say in the brain's pick
until it's switched to "live" after proving itself. Each expert's variables
come from variables.py (the shared variables file).

Two kinds of expert:
- "history": learns from past games (2010 on), so it can be backtested.
- "forward": uses data we only collect from now on (Kalshi prices, how the
  line moves), so it starts with no record and earns trust game by game.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

QUESTIONS = ("moneyline", "spread", "totals")
QUESTION_LABEL = {"moneyline": "Who wins", "spread": "Against the spread", "totals": "Over or under"}


@dataclass(frozen=True)
class Expert:
    name: str
    label: str
    idea: str                 # the idea, in plain words
    questions: tuple          # which questions it answers
    variables: tuple = ()     # from variables.py ("history" experts)
    source: str = "history"   # "history" or "forward"
    status: str = "live"      # "live" has a say in the brain; "trial" is only scored
    when: str = ""            # when it speaks, if not every game


EXPERTS = [
    Expert("ratings", "Power ratings",
           "Teams that have been strong all season win more than the line says.",
           ("moneyline", "spread"), ("elo", "elo_vs_line")),
    Expert("form", "Recent form",
           "Teams playing well over the last few weeks keep it going.",
           ("moneyline", "spread", "totals"),
           ("form_margin3", "form_margin8", "form_win5", "season_margin", "offense5", "defense5", "streak")),
    Expert("vs_line", "Beating the line",
           "Teams that keep beating the betting line are underrated by it.",
           ("moneyline", "spread"), ("ats_form8", "beat_line5")),
    Expert("scoring", "Scoring trends",
           "Recent scoring by both teams says whether the total is set too high or too low.",
           ("totals",), ("scoring_vs_total", "over_rate8", "total_beat5", "offense_sum5", "defense_sum5")),
    Expert("h2h", "Head to head",
           "How these two teams did in their last meetings.",
           ("moneyline", "spread", "totals"), ("h2h_wins", "h2h_margin", "h2h_cover", "h2h_total"),
           when="when the teams have met at least twice before"),
    Expert("schedule", "Rest and schedule",
           "Extra rest, byes, short weeks, rivals, night games and late-season games change results.",
           ("moneyline", "spread", "totals"),
           ("rest", "home_off_bye", "away_off_bye", "short_week", "division", "late_season", "primetime", "playoff")),
    Expert("venue", "Venue and travel",
           "Home field, long trips, early starts for West teams, altitude, domes and grass.",
           ("moneyline", "spread", "totals"),
           ("home_field", "travel", "west_early", "altitude", "dome", "grass")),
    Expert("weather", "Weather",
           "Cold, wind and rain hurt scoring and help the steadier team.",
           ("moneyline", "spread", "totals"),
           ("temp", "cold", "wind", "windy", "rain", "rainy"),
           when="outdoors in cold (40 F or less), wind (12 mph or more) or rain"),
    Expert("referee", "Referee",
           "Some referees' games lean home, lean over, or go well for certain teams.",
           ("moneyline", "spread", "totals"), ("ref_home", "ref_team", "ref_total"),
           when="once the referee is known (usually the week of the game)"),
    Expert("qb", "Quarterbacks and coaches",
           "A new or inexperienced starting QB, or a new coach, changes a team.",
           ("moneyline", "spread", "totals"), ("qb_change", "qb_new_any", "qb_experience", "coach_tenure")),
    Expert("all_in", "Everything model",
           "One model with the variables the first backtest kept for each bet type.",
           ("moneyline", "spread", "totals"), source="history",
           when="from 2023 on (its variables were chosen on 2015-2022)"),
    Expert("kalshi", "Kalshi price",
           "The Kalshi prediction market knows something the sportsbook line doesn't.",
           ("moneyline",), source="forward", when="when Kalshi has a market for the game"),
    Expert("line_move", "Line movement",
           "When the line moves during the week, it keeps going that way (sharp money).",
           ("moneyline",), source="forward",
           when="when the line has moved since we first saw it, a day or more earlier"),
]

BY_NAME = {e.name: e for e in EXPERTS}

# Ideas that need a data source before they can become experts.
WAITING_ON_DATA = [
    ("Injuries", "Now in use for over/under through the weather and injuries model (totals_model.py). "
                 "As an expert for who wins or the spread it added nothing in the bake-off (reports/METHODS.md)."),
    ("Pundits", "Picks from TV and web analysts, each trusted by its own track record. Needs a free source of their picks."),
]

VERSION = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]


def applies(e: Expert, ctx: pd.DataFrame) -> pd.Series:
    """Games where the expert has something to say (history experts)."""
    t = pd.Series(True, index=ctx.index)
    if e.name == "h2h":
        return ctx.h2h_n.fillna(0) >= 2
    if e.name == "weather":
        return (~ctx.indoor) & ((ctx.temp_f <= 40) | (ctx.wind_mph >= 12) | (ctx.rain_mm >= 0.5))
    if e.name == "referee":
        return ctx.referee.fillna("").astype(str).str.strip().ne("")
    return t


def variables_for(e: Expert, question: str, selected: dict) -> list[str]:
    if e.name == "all_in":
        return [v for v in selected.get(question, []) if v not in ("line",)]
    return list(e.variables)


def forward_calls(markets: pd.DataFrame, game_ids, market_logit: pd.Series, before: dict | None = None) -> dict:
    """Kalshi and line-move calls (home win chance) from the saved price log.

    markets: log/markets.csv. before: game_id -> time; only snapshots before it
    count (kickoff, so a call is always from before the game).
    Returns {expert: {game_id: (p, why)}}.
    """
    out = {"kalshi": {}, "line_move": {}}
    if markets is None or markets.empty:
        return out
    m = markets.copy()
    m["t"] = pd.to_datetime(m["at"], utc=True)
    m = m[m.game_id.isin(set(game_ids))]
    for gid, d in m.groupby("game_id"):
        d = d.sort_values("t")
        if before and gid in before:
            d = d[d.t < before[gid]]
        if d.empty:
            continue
        k = d.dropna(subset=["kalshi_home"])
        if len(k):
            p = float(k.kalshi_home.iloc[-1])
            if 0.01 < p < 0.99:
                out["kalshi"][gid] = (p, f"Kalshi has the home team at {p:.0%}")
        ln = d.dropna(subset=["line_home"])
        if len(ln) >= 2 and (ln.t.iloc[-1] - ln.t.iloc[0]) >= pd.Timedelta(hours=24):
            a, b = float(ln.line_home.iloc[0]), float(ln.line_home.iloc[-1])
            if 0.01 < a < 0.99 and 0.01 < b < 0.99:
                move = np.log(b / (1 - b)) - np.log(a / (1 - a))
                if abs(move) >= 0.02:
                    base = float(market_logit.get(gid, np.log(b / (1 - b))))
                    p = 1 / (1 + np.exp(-(base + move)))
                    out["line_move"][gid] = (p, f"Line moved from {a:.0%} to {b:.0%} for the home team")
    return out
