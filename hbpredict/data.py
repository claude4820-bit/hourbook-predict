"""Load and clean the nflverse games file.

Source: https://github.com/nflverse/nfldata (data/games.csv), free and public.
One row per game since 1999, with scores, the closing spread, total and
moneylines, rest days, roof and surface, starting QBs, coaches, referee,
stadium, and ESPN's event id (which Hourbook uses for its own game ids).
"""
from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"

# Teams that moved keep one rating: old code -> today's code.
FRANCHISE = {"STL": "LA", "SD": "LAC", "OAK": "LV"}

EASTERN = ZoneInfo("America/New_York")

COLS = [
    "game_id", "season", "game_type", "week", "gameday", "gametime",
    "away_team", "away_score", "home_team", "home_score", "location",
    "espn", "away_rest", "home_rest", "away_moneyline", "home_moneyline",
    "spread_line", "total_line", "div_game", "roof", "surface", "temp", "wind",
    "away_qb_id", "home_qb_id", "away_coach", "home_coach", "referee", "stadium_id",
]
OPTIONAL = ["away_qb_name", "home_qb_name"]  # kept when the file has them


def kickoff_utc(gameday: str, gametime) -> pd.Timestamp:
    """nflverse gives Eastern date and time; turn it into UTC."""
    t = gametime if isinstance(gametime, str) and ":" in gametime else "13:00"
    local = datetime.strptime(f"{gameday} {t}", "%Y-%m-%d %H:%M").replace(tzinfo=EASTERN)
    return pd.Timestamp(local.astimezone(timezone.utc))


def load(path_or_url: str = GAMES_URL) -> pd.DataFrame:
    raw = pd.read_csv(path_or_url, low_memory=False)
    missing = [c for c in COLS if c not in raw.columns]
    if missing:
        raise ValueError(f"games file is missing columns: {missing}")
    g = raw[COLS + [c for c in OPTIONAL if c in raw.columns]].copy()
    g["home"] = g.home_team.replace(FRANCHISE)
    g["away"] = g.away_team.replace(FRANCHISE)
    g["neutral"] = g.location.eq("Neutral")
    g["playoff"] = g.game_type.ne("REG")
    g["kickoff"] = [kickoff_utc(d, t) for d, t in zip(g.gameday, g.gametime)]
    g["et_hour"] = [int(t.split(":")[0]) if isinstance(t, str) and ":" in t else 13 for t in g.gametime]
    g["played"] = g.home_score.notna() & g.away_score.notna()
    g["margin"] = g.home_score - g.away_score  # home points minus away points
    g["points"] = g.home_score + g.away_score
    g["home_win"] = np.where(g.margin > 0, 1.0, np.where(g.margin < 0, 0.0, 0.5))
    g.loc[~g.played, "home_win"] = np.nan
    g["espn"] = pd.to_numeric(g.espn, errors="coerce").astype("Int64").astype(str).replace("<NA>", "")
    g["roof"] = g.roof.fillna("outdoors")
    g["indoor"] = g.roof.isin(["dome", "closed"])
    g = g.sort_values(["kickoff", "game_id"]).reset_index(drop=True)
    return g


def season_week_key(g: pd.DataFrame) -> pd.Series:
    """Sortable (season, week) key, e.g. 2023 week 5 -> 202305."""
    return g.season * 100 + g.week
