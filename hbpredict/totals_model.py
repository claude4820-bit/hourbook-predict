"""The weather and injuries model: how the study calls over/under by default.

It won the overnight bake-off (reports/METHODS.md). In an honest week-by-week replay over
2015 to now (3,179 games) it beat the closing total by 0.14 log-loss points per 100 games
(bootstrap p about 0.02), while the brain's blend of experts matched the line (-0.01). Its
confident calls (3 points or more from 50%) hit about 55%. It starts at the line (a coin
flip) and nudges from:

- weather: kickoff temperature, freezing, wind, strong wind, dome
- injuries: how much of both offenses and both defenses is Out or Doubtful (injuries.py)
- scoring ratings: the total that both teams' opponent-adjusted scoring says (ratings.py),
  next to the line itself

One logistic regression, strongly shrunk toward the line (ridge 1000), refit every week on
every earlier game. The old way, the brain's blend of experts, stays available: set
"totals" to "brain" in method.json.

A trial version adds the starting quarterback (new starters in the game, and away minus
home), trained on who actually started and called with the pre-game guess (starters.py).
It is logged next to the real call with no say in it, so it builds a live record.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import ratings
from .model import Logit

NAME = "weather_injuries"
LABEL = "Weather and injuries model"
METHODS = ("weather_injuries", "brain")
RIDGE = 1000.0
TRAIN_FROM = 2008
SCORE_FROM = 2023
EDGE = 0.03
FEATURES = ["temp_f", "cold", "wind_mph", "windy", "dome", "inj_sum_off", "inj_sum_def",
            "pts_total_120", "pts_total_300", "total_line"]
TRIAL = "qb_trial"
TRIAL_LABEL = "Weather, injuries and starting QB (trial)"
QB_FEATURES = ["qb_new_any", "qb_change"]


def method(root: Path) -> str:
    """Which way totals are called: method.json's "totals", else this model."""
    try:
        m = json.loads((root / "method.json").read_text()).get("totals")
    except (OSError, ValueError, AttributeError):
        m = None
    return m if m in METHODS else NAME


def kickoff_weather(ctx: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Temperature and wind as known at kickoff. Played outdoor games use the gamebook's
    own kickoff reading where it has one, because the archive's strongest wind over the
    three hours of play is partly measured after kickoff. Upcoming games use the forecast.
    (Scored both ways from 2023, the replay gained +0.20 with kickoff readings and +0.21
    with the archive, so the published record does not lean on after-kickoff weather.)"""
    temp, wind = ctx.temp_f.copy(), ctx.wind_mph.copy()
    if "temp" in ctx and "wind" in ctx:
        took = ctx.played & ~ctx.indoor
        gt, gw = pd.to_numeric(ctx.temp, errors="coerce"), pd.to_numeric(ctx.wind, errors="coerce")
        temp = temp.mask(took & gt.notna(), gt)
        wind = wind.mask(took & gw.notna(), gw)
    return temp, wind


def frame(ctx: pd.DataFrame) -> pd.DataFrame:
    """The model's inputs for every game (ctx needs weather and injuries attached)."""
    x = pd.DataFrame(index=ctx.index)
    out = ~ctx.indoor
    temp, wind = kickoff_weather(ctx)
    x["temp_f"] = temp
    x["cold"] = ((temp <= 32) & out).astype(float).where(temp.notna())
    x["wind_mph"] = wind
    x["windy"] = (wind >= 15).astype(float).where(wind.notna())
    x["dome"] = ctx.indoor.astype(float)
    for c in ("inj_sum_off", "inj_sum_def"):
        x[c] = ctx[c] if c in ctx else np.nan
    x["pts_total_120"] = ratings.expected_total(ctx, 120, from_season=TRAIN_FROM)
    x["pts_total_300"] = ratings.expected_total(ctx, 300, from_season=TRAIN_FROM)
    x["total_line"] = ctx.total_line
    if "home_qb_new" in ctx:
        x["qb_new_any"] = ctx.home_qb_new + ctx.away_qb_new
        x["qb_change"] = ctx.away_qb_new - ctx.home_qb_new
    pts = ctx.home_score + ctx.away_score
    x["y"] = np.where(pts > ctx.total_line, 1.0, np.where(pts < ctx.total_line, 0.0, np.nan))
    x["usable"] = ctx.played & ctx.total_line.notna() & x.y.notna() & ctx.season.ge(TRAIN_FROM)
    x["key"] = ctx.season * 100 + ctx.week
    return x


def fit(x: pd.DataFrame, rows, extra: list[str] | None = None) -> Logit | None:
    tr = x[rows & x.usable]
    if len(tr) < 500:
        return None
    # A variable that is mostly missing in training (rain, injuries before 2012) stays out.
    cols = [c for c in FEATURES + (extra or []) if c in tr and tr[c].notna().mean() > 0.5]
    return Logit(cols, ridge=RIDGE, intercept=True).fit(tr, tr.y.to_numpy())


def replay(ctx: pd.DataFrame, x: pd.DataFrame | None = None) -> pd.DataFrame:
    """Week by week from SCORE_FROM: fit on games before the week, call the week."""
    x = frame(ctx) if x is None else x
    out = []
    for k in sorted(x.key[x.usable & ctx.season.ge(SCORE_FROM)].unique()):
        mdl = fit(x, x.key < k)
        te = x.usable & x.key.eq(k)
        if mdl is None or not te.any():
            continue
        p = mdl.predict(x[te])
        out.append(pd.DataFrame({"game_id": ctx.game_id[te], "season": ctx.season[te], "week": ctx.week[te],
                                 "y": x.y[te], "p": p}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["game_id", "season", "week", "y", "p"])


def summary(r: pd.DataFrame, brain_replay: pd.DataFrame | None = None) -> dict:
    """The replay record, scored like the brain's (log loss gain per game x100 vs the line)."""
    def ll(y, p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    y, p = r.y.to_numpy(float), r.p.to_numpy(float)
    d = (np.log(2) - ll(y, p)) * 100
    conf = np.abs(p - 0.5) >= EDGE
    hit = (p >= 0.5) == (y == 1)
    by = pd.Series(d).groupby(r.season.to_numpy()).mean()
    out = {"n": int(len(r)), "vs_market": round(float(d.mean()), 3),
           "se": round(float(d.std(ddof=1) / np.sqrt(max(len(d), 2))), 3),
           "all_picks_hit": round(float(hit.mean()), 4) if len(r) else None,
           "confident": {"n": int(conf.sum()), "won": int((conf & hit).sum())},
           "seasons_up": int((by > 0).sum()), "seasons": int(len(by)),
           "by_season": {int(s): round(float(v), 3) for s, v in by.items()}}
    if brain_replay is not None and len(brain_replay):
        b = brain_replay[brain_replay.question == "totals"].set_index("game_id").brain.astype(float)
        z = r[r.game_id.isin(b.index)]
        db = (ll(z.y.to_numpy(float), b.reindex(z.game_id).to_numpy()) - ll(z.y.to_numpy(float), z.p.to_numpy(float))) * 100
        out["vs_brain"] = {"n": int(len(z)), "gain": round(float(db.mean()), 3),
                           "se": round(float(db.std(ddof=1) / np.sqrt(max(len(db), 2))), 3)}
    return out


GROUPS = {"weather": ["temp_f", "cold", "wind_mph", "windy", "dome"],
          "injuries": ["inj_sum_off", "inj_sum_def"],
          "ratings": ["pts_total_120", "pts_total_300", "total_line"]}


def why(mdl: Logit, row: pd.DataFrame, inj_known: bool = True) -> str:
    """The two strongest of weather, injuries and scoring ratings, each with its net push."""
    push = dict(zip(mdl.names, mdl.drivers(row)[0]))
    v = {c: float(row[c].iloc[0]) if c in row and pd.notna(row[c].iloc[0]) else None for c in FEATURES}
    net = {g: sum(push.get(c, 0.0) for c in cs) for g, cs in GROUPS.items()}
    parts = []
    for g in sorted(net, key=lambda k: -abs(net[k])):
        if len(parts) == 2 or abs(net[g]) < 0.01:
            break
        if g == "weather":
            if v["dome"]:
                text = "Indoors"
            elif v["temp_f"] is None:
                continue
            else:
                text = f"Weather {v['temp_f']:.0f} F" + (f", wind {v['wind_mph']:.0f} mph" if v["wind_mph"] is not None else "")
        elif g == "injuries":
            if v["inj_sum_off"] is None:
                continue
            text = (f"Injuries: about {v['inj_sum_off']:.1f} full-time players out on offense "
                    f"(a starting QB counts 3) and {v['inj_sum_def'] or 0:.1f} on defense")
        else:
            if v["pts_total_120"] is None or v["total_line"] is None:
                continue
            text = (f"Scoring ratings expect {v['pts_total_120']:.0f} recently and {v['pts_total_300']:.0f} "
                    f"over the longer run, against a line of {v['total_line']:g}")
        parts.append(f"{text} \u2192 {'over' if net[g] > 0 else 'under'}")
    out = "; ".join(parts) or "nothing stands out, stays near the line"
    return out if inj_known else out + " (no injury report for this week yet)"


def live(ctx: pd.DataFrame, idx, x: pd.DataFrame | None = None) -> dict:
    """Calls for the asked games: {game_id: {"p", "confident", "why"}}."""
    x = frame(ctx) if x is None else x
    mdl = fit(x, x.usable)
    out = {}
    if mdl is None:
        return out
    for i in idx:
        if pd.isna(ctx.total_line[i]):
            continue
        row = x.loc[[i]]
        p = float(mdl.predict(row)[0])
        known = bool(ctx.inj_known[i]) if "inj_known" in ctx else False
        out[ctx.game_id[i]] = {"p": p, "confident": abs(p - 0.5) >= EDGE, "why": why(mdl, row, known)}
    return out


def live_trial(ctx: pd.DataFrame, idx, x: pd.DataFrame | None, guesses: dict) -> dict:
    """The trial model's calls: {game_id: {"p", "why"}}. guesses: starters.by_game()."""
    x = frame(ctx) if x is None else x
    if not guesses or "qb_new_any" not in x:
        return {}
    mdl = fit(x, x.usable, QB_FEATURES)
    if mdl is None or not set(QB_FEATURES) <= set(mdl.names):
        return {}
    out = {}
    for i in idx:
        gs = guesses.get(ctx.game_id[i])
        if pd.isna(ctx.total_line[i]) or not gs or "home" not in gs or "away" not in gs:
            continue
        row = x.loc[[i]].copy()
        h, a = float(gs["home"]["new"]), float(gs["away"]["new"])
        row["qb_new_any"], row["qb_change"] = h + a, a - h
        p = float(mdl.predict(row)[0])
        push = dict(zip(mdl.names, mdl.drivers(row)[0]))
        qb = push.get("qb_new_any", 0.0) + push.get("qb_change", 0.0)
        who = "; ".join(f"{gs[s]['team']}: {gs[s]['why']}" for s in ("away", "home"))
        if h or a:
            who += f" \u2192 {'over' if qb > 0 else 'under'}"
        out[ctx.game_id[i]] = {"p": p, "why": f"Starting QBs: {who}"}
    return out
