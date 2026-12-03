"""Scoring ratings: how many points each offense scores and each defense allows, adjusted for
who they played, rebuilt every week from games already played.

For each week, a ridge regression on every earlier game (recent games count more, fading
with a time constant of TAU days): points = average + offense + opponent's defense + home
edge. The expected total for a game is both sides' expected points added up.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAM = 2.0          # pull toward average (in games' worth of evidence)
MIN_GAMES = 200    # team-games needed before ratings are trusted


def team_games(ctx: pd.DataFrame) -> pd.DataFrame:
    """One row per team per played game."""
    p = ctx[ctx.played]
    rows = []
    for s, o, sign in (("home", "away", 1), ("away", "home", -1)):
        rows.append(pd.DataFrame({"team": p[s], "opp": p[o], "kickoff": p.kickoff,
                                  "home": np.where(p.neutral, 0, sign), "pts": p[f"{s}_score"]}))
    return pd.concat(rows, ignore_index=True).sort_values("kickoff").reset_index(drop=True)


def _solve(rows: pd.DataFrame, ix: dict, lam: float) -> np.ndarray:
    n = len(ix)
    m = len(rows)
    X = np.zeros((m, 2 * n + 2))
    X[np.arange(m), rows.team.map(ix).to_numpy()] = 1
    X[np.arange(m), n + rows.opp.map(ix).to_numpy()] = 1
    X[:, -2] = 1.0
    X[:, -1] = rows.home.to_numpy()
    w = rows.w.to_numpy()
    P = np.eye(X.shape[1]) * lam
    P[-2, -2] = P[-1, -1] = 1e-6
    return np.linalg.solve(X.T @ (X * w[:, None]) + P, X.T @ (w * rows.pts.to_numpy()))


def expected_total(ctx: pd.DataFrame, tau_days: float, from_season: int = 2008,
                   lam: float = LAM) -> pd.Series:
    """Expected total points for every game from `from_season`, using only earlier games."""
    teams = sorted(set(ctx.home) | set(ctx.away))
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    obs = team_games(ctx)
    out = pd.Series(np.nan, index=ctx.index)
    want = ctx[ctx.season >= from_season]
    for (_, _), wk in want.groupby(["season", "week"]):
        start = wk.kickoff.min()
        prior = obs[obs.kickoff < start]
        if len(prior) < MIN_GAMES:
            continue
        age = (start - prior.kickoff).dt.total_seconds().to_numpy() / 86400
        w = np.exp(-age / tau_days)
        keep = w > 1e-3
        b = _solve(prior[keep].assign(w=w[keep]), ix, lam)
        hi, ai = wk.home.map(ix).to_numpy(), wk.away.map(ix).to_numpy()
        h = b[-1] * (~wk.neutral).to_numpy()
        home_pts = b[-2] + b[hi] + b[n + ai] + h
        away_pts = b[-2] + b[ai] + b[n + hi]
        out[wk.index] = home_pts + away_pts
    return out
