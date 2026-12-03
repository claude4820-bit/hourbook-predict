"""THE VARIABLES FILE: every candidate variable the bet models can use.

Each variable is worked out only from what was known before kickoff (earlier
games, the line, the weather forecast), so nothing leaks from the game itself.
Every bet file (bets/*.py) lists which of these it may use; the backtest then
keeps only the ones that actually help on past seasons.

Two kinds:
  game variables   one number per game, from the home team's side
                   (e.g. form_margin3 = home team's last-3 margin minus away team's)
  side variables   one number per team per game, for team-total props
                   (e.g. side_off5 = this team's last-5 points minus its implied total)

To add a variable: write a function below with @game(...) or @side(...),
then add its name to the USES list of the bet files that should try it.
VERSION changes whenever this file changes, and every backtest and pick
records the VERSION it used.
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import elo as elo_mod
from .places import HIGH_ALTITUDE, TEAM_TZ, venue_tz

VERSION = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]


@dataclass(frozen=True)
class Var:
    name: str
    label: str      # plain words, shown in reports and on Hourbook
    kind: str       # "game" or "side"
    fn: Callable


REGISTRY: dict[str, Var] = {}


def game(name: str, label: str):
    def wrap(fn):
        REGISTRY[name] = Var(name, label, "game", fn)
        return fn
    return wrap


def side(name: str, label: str):
    def wrap(fn):
        REGISTRY[name] = Var(name, label, "side", fn)
        return fn
    return wrap


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------------------
# Context: the building blocks the variables are made from
# ---------------------------------------------------------------------------

def no_vig_home(ml_home, ml_away):
    """Home win chance from American moneylines with the bookmaker's margin removed."""
    def imp(o):
        return np.where(o < 0, -o / (-o + 100.0), 100.0 / (o + 100.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        h, a = imp(np.asarray(ml_home, float)), imp(np.asarray(ml_away, float))
        return h / (h + a)


def market_home_prob(g: pd.DataFrame) -> pd.Series:
    """The betting market's home win chance: moneylines when given, else the spread."""
    from_ml = pd.Series(no_vig_home(g.home_moneyline, g.away_moneyline), index=g.index)
    from_spread = 1 / (1 + np.exp(-g.spread_line / 7.9))
    ok = g.home_moneyline.notna() & g.away_moneyline.notna() & (g.home_moneyline.abs() >= 100) & (g.away_moneyline.abs() >= 100)
    return from_ml.where(ok, from_spread)


def _team_long(g: pd.DataFrame) -> pd.DataFrame:
    """Each played game twice, once from each team's side."""
    p = g[g.played].copy()
    rows = []
    for s, o, sign in (("home", "away", 1), ("away", "home", -1)):
        line = sign * p.spread_line  # expected margin for this team
        implied = p.total_line / 2 + line / 2
        d = pd.DataFrame({
            "team": p[s], "kickoff": p.kickoff, "season": p.season,
            "pf": p[f"{s}_score"], "pa": p[f"{o}_score"],
        })
        d["margin"] = d.pf - d.pa
        d["win"] = np.sign(d.margin).map({1: 1.0, 0: 0.5, -1: 0.0})
        d["vs_line"] = d.margin - line
        d["cover"] = np.sign(d.vs_line).map({1: 1.0, 0: 0.5, -1: 0.0})
        d["total_vs_line"] = p.points - p.total_line
        d["over"] = np.sign(d.total_vs_line).map({1: 1.0, 0: 0.5, -1: 0.0})
        d["pts_vs_implied"] = d.pf - implied
        d["allowed_vs_implied"] = d.pa - (p.total_line / 2 - line / 2)
        d["game_pts"] = p.points
        rows.append(d)
    t = pd.concat(rows).sort_values(["team", "kickoff"]).reset_index(drop=True)
    grp = t.groupby("team", group_keys=False)

    def roll(col, n):
        return grp[col].apply(lambda x: x.rolling(n, min_periods=1).mean())

    t["margin3"] = roll("margin", 3)
    t["margin8"] = roll("margin", 8)
    t["win5"] = roll("win", 5)
    t["pf5"] = roll("pf", 5)
    t["pa5"] = roll("pa", 5)
    t["cover8"] = roll("cover", 8)
    t["vsline5"] = roll("vs_line", 5)
    t["tvl5"] = roll("total_vs_line", 5)
    t["over8"] = roll("over", 8)
    t["gpts5"] = roll("game_pts", 5)
    t["pvi5"] = roll("pts_vs_implied", 5)
    t["avi5"] = roll("allowed_vs_implied", 5)
    t["season_margin"] = t.groupby(["team", "season"]).margin.transform(lambda x: x.expanding().mean())
    # Signed streak: +3 = won last three, -2 = lost last two.
    streaks = []
    for _, x in t.groupby("team").win:
        s = 0
        out = []
        for w in x:
            s = (s + 1 if s > 0 else 1) if w == 1 else ((s - 1 if s < 0 else -1) if w == 0 else 0)
            out.append(s)
        streaks.append(pd.Series(out, index=x.index))
    t["streak"] = pd.concat(streaks)
    return t


FORM_COLS = ["margin3", "margin8", "win5", "pf5", "pa5", "cover8", "vsline5", "tvl5",
             "over8", "gpts5", "pvi5", "avi5", "season_margin", "streak", "season"]


def _attach_form(g: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """For each game, each team's form going in (from earlier games only)."""
    out = g.copy()
    right = t[["team", "kickoff"] + FORM_COLS].rename(columns={"season": "form_season"}).sort_values("kickoff")
    for s in ("home", "away"):
        left = out[[s, "kickoff"]].rename(columns={s: "team"}).reset_index().sort_values("kickoff")
        m = pd.merge_asof(left, right, on="kickoff", by="team", allow_exact_matches=False, direction="backward")
        m = m.set_index("index").sort_index()
        # Season-to-date margin only counts this season.
        m.loc[m.form_season != out.season, "season_margin"] = np.nan
        for c in FORM_COLS:
            if c == "season":
                continue
            out[f"{s}_{c}"] = m[c]
    return out


def _head_to_head(g: pd.DataFrame) -> pd.DataFrame:
    """Last five meetings between the two teams, from the home team's side."""
    hist: dict[frozenset, deque] = defaultdict(lambda: deque(maxlen=5))
    cols = {k: np.full(len(g), np.nan) for k in ("h2h_n", "h2h_wins", "h2h_margin", "h2h_cover", "h2h_total", "h2h_home_pts", "h2h_away_pts")}
    for i, r in enumerate(g.itertuples(index=False)):
        key = frozenset((r.home, r.away))
        past = hist[key]
        if past:
            wins = margins = covers = totals = hp = ap = 0.0
            for m in past:  # m: (winner, margin_for_first, team_first, cover_first, total_vs_line, pts dict)
                first = m["team"]
                sgn = 1 if first == r.home else -1
                margins += sgn * m["margin"]
                wins += 1.0 if sgn * m["margin"] > 0 else (0.5 if m["margin"] == 0 else 0.0)
                covers += (m["cover"] if sgn == 1 else 1 - m["cover"])
                totals += m["tvl"]
                hp += m["pts"][r.home]
                ap += m["pts"][r.away]
            n = len(past)
            cols["h2h_n"][i] = n
            cols["h2h_wins"][i] = wins / n - 0.5
            cols["h2h_margin"][i] = margins / n
            cols["h2h_cover"][i] = covers / n - 0.5
            cols["h2h_total"][i] = totals / n
            cols["h2h_home_pts"][i] = hp / n
            cols["h2h_away_pts"][i] = ap / n
        if r.played:
            vs = r.margin - r.spread_line
            past.append({
                "team": r.home, "margin": r.margin,
                "cover": 1.0 if vs > 0 else (0.5 if vs == 0 else 0.0),
                "tvl": r.points - r.total_line,
                "pts": {r.home: r.home_score, r.away: r.away_score},
            })
    return pd.DataFrame(cols, index=g.index)


def _referee(g: pd.DataFrame) -> pd.DataFrame:
    """The referee's past games: home teams' record with them, scoring vs the
    total, and each team's own record with this referee. Shrunk toward
    average so a referee with few games doesn't look extreme."""
    ref_home, ref_n, ref_tvl = defaultdict(float), defaultdict(int), defaultdict(float)
    team_w, team_n = defaultdict(float), defaultdict(int)
    league_home, league_n = 0.0, 0
    out = {k: np.full(len(g), np.nan) for k in ("ref_home", "ref_total", "ref_team")}
    K_REF, K_TEAM = 30.0, 6.0
    for i, r in enumerate(g.itertuples(index=False)):
        ref = r.referee if isinstance(r.referee, str) and r.referee.strip() else None
        base = league_home / league_n if league_n else 0.57
        if ref:
            n = ref_n[ref]
            out["ref_home"][i] = (ref_home[ref] + K_REF * base) / (n + K_REF) - base
            out["ref_total"][i] = ref_tvl[ref] / (n + K_REF)
            hw = (team_w[(ref, r.home)] + K_TEAM * 0.5) / (team_n[(ref, r.home)] + K_TEAM)
            aw = (team_w[(ref, r.away)] + K_TEAM * 0.5) / (team_n[(ref, r.away)] + K_TEAM)
            out["ref_team"][i] = hw - aw
        if r.played:
            hw_ = r.home_win
            league_home += hw_
            league_n += 1
            if ref:
                ref_home[ref] += hw_
                ref_n[ref] += 1
                ref_tvl[ref] += r.points - r.total_line
                team_w[(ref, r.home)] += hw_
                team_n[(ref, r.home)] += 1
                team_w[(ref, r.away)] += 1 - hw_
                team_n[(ref, r.away)] += 1
    return pd.DataFrame(out, index=g.index)


def _qb_and_coach(g: pd.DataFrame) -> pd.DataFrame:
    """New starting QB (not last game's starter), QB starts so far, coach games with the team."""
    last_qb: dict[str, str] = {}
    qb_starts: dict[str, int] = defaultdict(int)
    coach_games: dict[tuple, int] = defaultdict(int)
    out = {k: np.zeros(len(g)) for k in ("home_qb_new", "away_qb_new", "home_qb_starts", "away_qb_starts", "home_coach_games", "away_coach_games")}
    for i, r in enumerate(g.itertuples(index=False)):
        for s in ("home", "away"):
            team = getattr(r, s)
            qb = getattr(r, f"{s}_qb_id")
            qb = qb if isinstance(qb, str) else None
            out[f"{s}_qb_new"][i] = 1.0 if (qb and team in last_qb and last_qb[team] != qb) else 0.0
            out[f"{s}_qb_starts"][i] = qb_starts[qb] if qb else 0
            coach = getattr(r, f"{s}_coach")
            out[f"{s}_coach_games"][i] = coach_games[(team, coach)] if isinstance(coach, str) else 0
        if r.played:
            for s in ("home", "away"):
                team = getattr(r, s)
                qb = getattr(r, f"{s}_qb_id")
                if isinstance(qb, str):
                    last_qb[team] = qb
                    qb_starts[qb] += 1
                coach = getattr(r, f"{s}_coach")
                if isinstance(coach, str):
                    coach_games[(team, coach)] += 1
    return pd.DataFrame(out, index=g.index)


def build_context(g: pd.DataFrame, elo_params: elo_mod.EloParams = elo_mod.EloParams()) -> pd.DataFrame:
    """Everything the variables need, one row per game. `g` must already have
    weather attached (weather.attach)."""
    ctx = g.copy()
    e, _, _ = elo_mod.run(ctx, elo_params)
    ctx = pd.concat([ctx, e], axis=1)
    ctx["market_prob"] = market_home_prob(ctx)
    ctx = _attach_form(ctx, _team_long(ctx))
    ctx = pd.concat([ctx, _head_to_head(ctx), _referee(ctx), _qb_and_coach(ctx)], axis=1)
    vtz = np.array([venue_tz(s, h) for s, h in zip(ctx.stadium_id, ctx.home_team)])
    ctx["home_travel"] = np.abs(ctx.home_team.map(TEAM_TZ).fillna(-5).to_numpy() - vtz)
    ctx["away_travel"] = np.abs(ctx.away_team.map(TEAM_TZ).fillna(-5).to_numpy() - vtz)
    ctx["away_tz"] = ctx.away_team.map(TEAM_TZ).fillna(-5)
    ctx["venue_tz"] = vtz
    ctx["implied_home"] = ctx.total_line / 2 + ctx.spread_line / 2
    ctx["implied_away"] = ctx.total_line / 2 - ctx.spread_line / 2
    return ctx


def _diff(ctx, col):
    return ctx[f"home_{col}"] - ctx[f"away_{col}"]


def _outdoor(ctx):
    return ~ctx.indoor


# ---------------------------------------------------------------------------
# Game variables (home team's side)
# ---------------------------------------------------------------------------

# Market and ratings
@game("line", "Betting line (home win chance, de-vigged)")
def v_line(c): return logit(c.market_prob)

@game("spread_size", "Spread (points home is favored by)")
def v_spread_size(c): return c.spread_line

@game("total_line", "Total points line")
def v_total_line(c): return c.total_line

@game("elo", "Elo rating gap (with home edge)")
def v_elo(c): return c.elo_diff / 100.0

@game("elo_vs_line", "Elo margin minus the spread")
def v_elo_vs_line(c): return c.elo_margin - c.spread_line

@game("home_field", "Home field (not a neutral site)")
def v_home_field(c): return (~c.neutral).astype(float)

# Recent form
@game("form_margin3", "Point margin, last 3 games")
def v_form_margin3(c): return _diff(c, "margin3")

@game("form_margin8", "Point margin, last 8 games")
def v_form_margin8(c): return _diff(c, "margin8")

@game("form_win5", "Win rate, last 5 games")
def v_form_win5(c): return _diff(c, "win5")

@game("season_margin", "Point margin this season")
def v_season_margin(c): return _diff(c, "season_margin")

@game("offense5", "Points scored, last 5 games")
def v_offense5(c): return _diff(c, "pf5")

@game("defense5", "Points allowed, last 5 games")
def v_defense5(c): return _diff(c, "pa5")

@game("ats_form8", "Covered the spread, last 8 games")
def v_ats_form8(c): return _diff(c, "cover8")

@game("beat_line5", "Beat the spread by, last 5 games")
def v_beat_line5(c): return _diff(c, "vsline5")

@game("streak", "Win or loss streak")
def v_streak(c): return _diff(c, "streak")

# Totals form
@game("scoring_vs_total", "Both teams' recent game totals minus this line")
def v_scoring_vs_total(c): return (c.home_gpts5 + c.away_gpts5) / 2 - c.total_line

@game("over_rate8", "Both teams' overs, last 8 games")
def v_over_rate8(c): return (c.home_over8 + c.away_over8) / 2 - 0.5

@game("total_beat5", "Both teams' recent totals vs their lines")
def v_total_beat5(c): return (c.home_tvl5 + c.away_tvl5) / 2

@game("spread_abs", "How lopsided the spread is")
def v_spread_abs(c): return c.spread_line.abs()

@game("qb_new_any", "New starting QBs in the game")
def v_qb_new_any(c): return c.home_qb_new + c.away_qb_new

@game("offense_sum5", "Both teams' points scored, last 5")
def v_offense_sum5(c): return (c.home_pf5 + c.away_pf5) - c.total_line

@game("defense_sum5", "Both teams' points allowed, last 5")
def v_defense_sum5(c): return (c.home_pa5 + c.away_pa5) - c.total_line

# Head-to-head (last five meetings)
@game("h2h_wins", "Head-to-head wins, last 5 meetings")
def v_h2h_wins(c): return c.h2h_wins

@game("h2h_margin", "Head-to-head margin, last 5 meetings")
def v_h2h_margin(c): return c.h2h_margin

@game("h2h_cover", "Head-to-head covers, last 5 meetings")
def v_h2h_cover(c): return c.h2h_cover

@game("h2h_total", "Head-to-head totals vs line, last 5 meetings")
def v_h2h_total(c): return c.h2h_total

# Schedule and travel
@game("rest", "Rest days (home minus away)")
def v_rest(c): return (c.home_rest.fillna(7) - c.away_rest.fillna(7)).clip(-7, 7)

@game("home_off_bye", "Home team coming off a bye")
def v_home_off_bye(c): return (c.home_rest >= 13).astype(float)

@game("away_off_bye", "Away team coming off a bye")
def v_away_off_bye(c): return (c.away_rest >= 13).astype(float)

@game("short_week", "Short week (Thursday game)")
def v_short_week(c): return ((c.home_rest <= 5) | (c.away_rest <= 5)).astype(float)

@game("division", "Division rivals")
def v_division(c): return c.div_game.fillna(0).astype(float)

@game("playoff", "Playoff game")
def v_playoff(c): return c.playoff.astype(float)

@game("late_season", "Late in the season (week 13+)")
def v_late_season(c): return (c.week >= 13).astype(float)

@game("primetime", "Night game")
def v_primetime(c): return (c.et_hour >= 19).astype(float)

@game("travel", "Time zones traveled (away minus home)")
def v_travel(c): return c.away_travel - c.home_travel

@game("west_early", "West coast team in an early East game")
def v_west_early(c): return ((c.away_tz <= -8) & (c.venue_tz >= -5) & (c.et_hour < 14)).astype(float)

@game("altitude", "Visiting Denver or Mexico City")
def v_altitude(c): return c.stadium_id.isin(HIGH_ALTITUDE).astype(float)

# Venue and weather
@game("dome", "Indoors (dome or closed roof)")
def v_dome(c): return c.indoor.astype(float)

@game("grass", "Natural grass")
def v_grass(c): return c.surface.fillna("").str.strip().eq("grass").astype(float)

@game("temp", "Temperature at kickoff (F)")
def v_temp(c): return c.temp_f

@game("cold", "Freezing (32 F or colder, outdoors)")
def v_cold(c): return ((c.temp_f <= 32) & _outdoor(c)).astype(float)

@game("wind", "Wind (mph)")
def v_wind(c): return c.wind_mph

@game("windy", "Windy (15 mph or more)")
def v_windy(c): return (c.wind_mph >= 15).astype(float)

@game("rain", "Rain during the game (mm)")
def v_rain(c): return np.log1p(c.rain_mm)

@game("rainy", "Real rain (over 1 mm)")
def v_rainy(c): return (c.rain_mm > 1).astype(float).where(c.rain_mm.notna())

# Referee
@game("ref_home", "Referee's record with home teams")
def v_ref_home(c): return c.ref_home

@game("ref_team", "Each team's record with this referee")
def v_ref_team(c): return c.ref_team

@game("ref_total", "Referee's games vs the total")
def v_ref_total(c): return c.ref_total

# Quarterbacks and coaches
@game("qb_change", "New starting QB (away minus home)")
def v_qb_change(c): return c.away_qb_new - c.home_qb_new

@game("qb_experience", "QB starts so far (home minus away)")
def v_qb_experience(c): return np.log1p(c.home_qb_starts) - np.log1p(c.away_qb_starts)

@game("coach_tenure", "Coach's games with the team (home minus away)")
def v_coach_tenure(c): return np.log1p(c.home_coach_games) - np.log1p(c.away_coach_games)


# ---------------------------------------------------------------------------
# Side variables (team-total props): s = this team, o = the other team
# ---------------------------------------------------------------------------

@side("side_implied", "Team's implied points from the lines")
def s_implied(c, s, o): return c[f"implied_{s}"]

@side("side_off5", "Team's last-5 points vs its lines")
def s_off5(c, s, o): return c[f"{s}_pvi5"]

@side("side_opp_def5", "Opponent's last-5 points allowed vs its lines")
def s_opp_def5(c, s, o): return c[f"{o}_avi5"]

@side("side_is_home", "Playing at home")
def s_is_home(c, s, o): return pd.Series(1.0 if s == "home" else 0.0, index=c.index) * (~c.neutral)

@side("side_rest", "Rest days vs opponent")
def s_rest(c, s, o): return (c[f"{s}_rest"].fillna(7) - c[f"{o}_rest"].fillna(7)).clip(-7, 7)

@side("side_qb_new", "Team has a new starting QB")
def s_qb_new(c, s, o): return c[f"{s}_qb_new"]

@side("side_opp_qb_new", "Opponent has a new starting QB")
def s_opp_qb_new(c, s, o): return c[f"{o}_qb_new"]

@side("side_h2h_pts", "Team's points in last 5 meetings vs implied")
def s_h2h_pts(c, s, o): return c[f"h2h_{s}_pts"] - c[f"implied_{s}"]

@side("side_elo", "Elo gap from this team's side")
def s_elo(c, s, o): return (c.elo_diff if s == "home" else -c.elo_diff) / 100.0

@side("side_wind", "Wind (mph)")
def s_wind(c, s, o): return c.wind_mph

@side("side_rain", "Rain during the game (mm)")
def s_rain(c, s, o): return np.log1p(c.rain_mm)

@side("side_cold", "Freezing (32 F or colder, outdoors)")
def s_cold(c, s, o): return ((c.temp_f <= 32) & _outdoor(c)).astype(float)

@side("side_dome", "Indoors")
def s_dome(c, s, o): return c.indoor.astype(float)


def game_matrix(ctx: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    return pd.DataFrame({n: np.asarray(REGISTRY[n].fn(ctx), dtype=float) for n in names}, index=ctx.index)


def side_matrix(ctx: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Two rows per game: the home team's then the away team's."""
    parts = []
    for s, o in (("home", "away"), ("away", "home")):
        d = pd.DataFrame({n: np.asarray(REGISTRY[n].fn(ctx, s, o), dtype=float) for n in names}, index=ctx.index)
        d["side"] = s
        d["game_row"] = ctx.index
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def label(name: str) -> str:
    v = REGISTRY.get(name)
    return v.label if v else name


def count() -> dict[str, int]:
    k = defaultdict(int)
    for v in REGISTRY.values():
        k[v.kind] += 1
    return dict(k)
