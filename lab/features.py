"""Extra pre-game features for the method study (lab only; the live pipeline doesn't import this).

Everything here is computed from games that finished before the game it describes:
- epa_*: decayed averages of each team's play-by-play efficiency (nflverse pbp, free).
- rt_*: opponent-adjusted ratings refit every week (ridge on margins or on EPA).
- inj_*: how much of each team's regular playing time is listed Out or Doubtful.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEAGUE = None


def _ewm_pre(t: pd.DataFrame, cols, half_life: float, revert: float) -> pd.DataFrame:
    """Per team, the decayed average of `cols` over games BEFORE each row (row order = time).
    At each new season, pull a share `revert` back toward the league mean."""
    a = 1 - 0.5 ** (1 / half_life)
    means = t[cols].mean()
    out = np.full((len(t), len(cols)), np.nan)
    for team, idx in t.groupby("team").indices.items():
        idx = np.sort(idx)
        s = means.to_numpy().copy()
        season = None
        for i in idx:
            if season is not None and t.season.iat[i] != season:
                s = means.to_numpy() + (1 - revert) * (s - means.to_numpy())
            season = t.season.iat[i]
            out[i] = s
            x = t[cols].iloc[i].to_numpy(dtype=float)
            ok = ~np.isnan(x)
            s[ok] = (1 - a) * s[ok] + a * x[ok]
    return pd.DataFrame(out, columns=[f"{c}" for c in cols], index=t.index)


EPA_COLS = ["off_epa", "off_success", "off_pass_epa", "off_rush_epa", "off_early_epa", "off_neutral_epa",
            "def_epa", "def_success", "def_pass_epa", "def_rush_epa", "def_early_epa", "def_neutral_epa",
            "off_pass_rate", "off_plays", "def_plays", "off_turnovers", "def_turnovers"]


def epa_features(ctx: pd.DataFrame, pbp: pd.DataFrame, half_life: float = 8.0, revert: float = 0.4) -> pd.DataFrame:
    """Home and away pre-game EPA averages joined onto ctx by game_id."""
    k = ctx[["game_id", "kickoff", "season", "home", "away"]]
    long = pd.concat([
        k.rename(columns={"home": "team"})[["game_id", "kickoff", "season", "team"]].assign(side="home"),
        k.rename(columns={"away": "team"})[["game_id", "kickoff", "season", "team"]].assign(side="away"),
    ])
    long = long.merge(pbp.drop(columns=["season"]), on=["game_id", "team"], how="left")
    long = long.sort_values(["kickoff", "game_id", "side"]).reset_index(drop=True)
    pre = _ewm_pre(long, EPA_COLS, half_life, revert)
    long = pd.concat([long[["game_id", "side"]], pre], axis=1)
    h = long[long.side == "home"].drop(columns="side").add_prefix("home_").rename(columns={"home_game_id": "game_id"})
    a = long[long.side == "away"].drop(columns="side").add_prefix("away_").rename(columns={"away_game_id": "game_id"})
    f = k[["game_id"]].merge(h, on="game_id", how="left").merge(a, on="game_id", how="left")
    f.index = ctx.index
    # Net edges, home minus away. Defense columns are EPA allowed (lower is better).
    out = pd.DataFrame(index=ctx.index)
    out["epa_net"] = (f.home_off_epa - f.home_def_epa) - (f.away_off_epa - f.away_def_epa)
    out["epa_pass_net"] = (f.home_off_pass_epa - f.home_def_pass_epa) - (f.away_off_pass_epa - f.away_def_pass_epa)
    out["epa_rush_net"] = (f.home_off_rush_epa - f.home_def_rush_epa) - (f.away_off_rush_epa - f.away_def_rush_epa)
    out["succ_net"] = (f.home_off_success - f.home_def_success) - (f.away_off_success - f.away_def_success)
    out["epa_neutral_net"] = (f.home_off_neutral_epa - f.home_def_neutral_epa) - (f.away_off_neutral_epa - f.away_def_neutral_epa)
    out["epa_early_net"] = (f.home_off_early_epa - f.home_def_early_epa) - (f.away_off_early_epa - f.away_def_early_epa)
    out["to_net"] = (f.home_def_turnovers - f.home_off_turnovers) - (f.away_def_turnovers - f.away_off_turnovers)
    # Totals: both offenses against both defenses, and pace.
    out["epa_sum"] = (f.home_off_epa + f.away_def_epa) + (f.away_off_epa + f.home_def_epa)
    out["succ_sum"] = (f.home_off_success + f.away_def_success) + (f.away_off_success + f.home_def_success)
    out["plays_sum"] = f.home_off_plays + f.away_off_plays + f.home_def_plays + f.away_def_plays
    out["pass_rate_sum"] = f.home_off_pass_rate + f.away_off_pass_rate
    return out


def _ridge_ratings(rows: pd.DataFrame, teams: list[str], lam: float, two_sided: bool):
    """rows: team, opp, home(+1/-1/0), y, w. One-sided: y = mu + r_team - r_opp + h*home.
    Two-sided (offense/defense): y = mu + o_team + d_opp + h*home."""
    n_t = len(teams)
    ix = {t: i for i, t in enumerate(teams)}
    ti = rows.team.map(ix).to_numpy()
    oi = rows.opp.map(ix).to_numpy()
    m = len(rows)
    if two_sided:
        X = np.zeros((m, 2 * n_t + 2))
        X[np.arange(m), ti] = 1
        X[np.arange(m), n_t + oi] = 1
    else:
        X = np.zeros((m, n_t + 2))
        X[np.arange(m), ti] = 1
        X[np.arange(m), oi] = -1
    X[:, -2] = 1.0
    X[:, -1] = rows.home.to_numpy()
    w = rows.w.to_numpy()
    P = np.eye(X.shape[1]) * lam
    P[-2, -2] = P[-1, -1] = 1e-6
    A = X.T @ (X * w[:, None]) + P
    b = X.T @ (w * rows.y.to_numpy())
    beta = np.linalg.solve(A, b)
    return beta, ix, n_t


def weekly_ratings(ctx: pd.DataFrame, long_obs: pd.DataFrame, value: str, tau_days: float, lam: float,
                   two_sided: bool, revert_days: float = 0.0) -> pd.DataFrame:
    """For each (season, week) refit on observations that finished before that week's first kickoff.
    long_obs: team, opp, home, kickoff, value. Returns per-game predicted home minus away (one-sided)
    or home offense vs away defense and the reverse (two-sided)."""
    teams = sorted(set(ctx.home) | set(ctx.away))
    obs = long_obs.dropna(subset=[value]).sort_values("kickoff")
    keys = ctx.groupby(["season", "week"]).kickoff.min().sort_values()
    out = pd.DataFrame(index=ctx.index, columns=["a", "b"], dtype=float)
    ok_ts = obs.kickoff.to_numpy()
    for (s, wk), start in keys.items():
        prior = obs[ok_ts < start]
        if len(prior) < 200:
            continue
        age = (start - prior.kickoff).dt.total_seconds().to_numpy() / 86400
        w = np.exp(-age / tau_days)
        keep = w > 1e-3
        r = prior[keep].assign(w=w[keep], y=prior[keep][value].to_numpy())
        beta, ix, n_t = _ridge_ratings(r, teams, lam, two_sided)
        rows = ctx[(ctx.season == s) & (ctx.week == wk)]
        hi = rows.home.map(ix).to_numpy()
        ai = rows.away.map(ix).to_numpy()
        h = beta[-1] * (~rows.neutral).to_numpy()
        if two_sided:
            out.loc[rows.index, "a"] = beta[-2] + beta[hi] + beta[n_t + ai] + h   # home offense vs away defense
            out.loc[rows.index, "b"] = beta[-2] + beta[ai] + beta[n_t + hi]       # away offense vs home defense
        else:
            out.loc[rows.index, "a"] = beta[hi] - beta[ai] + h
    return out


def team_obs(ctx: pd.DataFrame, pbp: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per team per played game: margin, points, and (if given) offensive EPA."""
    p = ctx[ctx.played]
    rows = []
    for s, o, sign in (("home", "away", 1), ("away", "home", -1)):
        d = pd.DataFrame({"game_id": p.game_id, "team": p[s], "opp": p[o], "kickoff": p.kickoff,
                          "home": np.where(p.neutral, 0, sign), "margin": sign * p.margin,
                          "pts": p[f"{s}_score"]})
        rows.append(d)
    t = pd.concat(rows, ignore_index=True)
    if pbp is not None:
        t = t.merge(pbp[["game_id", "team", "off_epa", "off_success"]], on=["game_id", "team"], how="left")
    return t


FR = {"STL": "LA", "SD": "LAC", "OAK": "LV", "LAR": "LA", "JAC": "JAX", "WSH": "WAS", "ARZ": "ARI",
      "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}


def _norm(n) -> str:
    import re
    n = str(n).lower()
    n = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", n)
    return re.sub(r"[^a-z]", "", n)


def injury_features(ctx: pd.DataFrame, inj: pd.DataFrame, snaps: pd.DataFrame, look: int = 6) -> pd.DataFrame:
    """Share of each team's regular snaps listed Out (1.0) or Doubtful (0.75) on the final report.
    A player's share is his average over his last `look` games played before this week."""
    sn = snaps.copy()
    sn["team"] = sn.team.replace(FR)
    sn["key"] = sn.player.map(_norm)
    sn["t"] = sn.season * 100 + sn.week
    sn = sn.sort_values("t")
    sn["off"] = sn.offense_pct.fillna(0)
    sn["deff"] = sn.defense_pct.fillna(0)
    grp = sn.groupby(["team", "key"])
    # Average over the player's previous `look` games (shifted: this week's snaps are not known yet).
    sn["off_pre"] = grp.off.transform(lambda x: x.shift(1).rolling(look, min_periods=1).mean())
    sn["def_pre"] = grp.deff.transform(lambda x: x.shift(1).rolling(look, min_periods=1).mean())
    sn["last_t"] = grp.t.shift(1)
    # For a week a player missed, his importance is his average as of his last game played.
    last = sn[["team", "key", "t", "off", "deff", "position"]].copy()
    rows = []
    iq = inj.copy()
    iq["team"] = iq.team.replace(FR)
    iq["key"] = iq.full_name.map(_norm)
    iq["t"] = iq.season * 100 + iq.week
    iq["w"] = iq.report_status.map({"Out": 1.0, "Doubtful": 0.75}).fillna(0.0)
    iq = iq[iq.w > 0]
    # Importance as of before week t: mean of up to `look` most recent games with t' < t.
    by = {k: v for k, v in last.groupby(["team", "key"])}
    off_imp, def_imp, isqb = [], [], []
    for r in iq.itertuples(index=False):
        h = by.get((r.team, r.key))
        if h is None:
            off_imp.append(0.0); def_imp.append(0.0); isqb.append(r.position == "QB"); continue
        prev = h[(h.t < r.t) & (h.t >= r.t - 200)].tail(look)  # within about the last two seasons
        off_imp.append(float(prev.off.mean()) if len(prev) else 0.0)
        def_imp.append(float(prev.deff.mean()) if len(prev) else 0.0)
        isqb.append(r.position == "QB")
    iq["off_imp"] = off_imp
    iq["def_imp"] = def_imp
    iq["isqb"] = isqb
    iq["qb_out"] = np.where(iq.isqb, iq.w * (iq.off_imp >= 0.5), 0.0)
    iq["off_out"] = np.where(iq.isqb, 0.0, iq.w * iq.off_imp)
    iq["def_out"] = iq.w * iq.def_imp
    team_week = iq.groupby(["season", "week", "team"])[["qb_out", "off_out", "def_out"]].sum()
    out = pd.DataFrame(index=ctx.index)
    for side in ("home", "away"):
        k = pd.MultiIndex.from_arrays([ctx.season, ctx.week, ctx[side]])
        tw = team_week.reindex(k)
        for c in ("qb_out", "off_out", "def_out"):
            out[f"{side}_{c}"] = tw[c].to_numpy()
    has = ctx.season >= 2012
    for c in out.columns:
        out[c] = out[c].where(~has, out[c].fillna(0.0))
    out["inj_qb"] = out.home_qb_out - out.away_qb_out
    out["inj_off"] = out.home_off_out - out.away_off_out
    out["inj_def"] = out.home_def_out - out.away_def_out
    out["inj_all"] = out.inj_off + out.inj_def + 3 * out.inj_qb
    out["inj_sum_off"] = out.home_off_out + out.away_off_out + 3 * (out.home_qb_out + out.away_qb_out)
    out["inj_sum_def"] = out.home_def_out + out.away_def_out
    return out
