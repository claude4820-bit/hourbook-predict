"""Who's out: nflverse injury reports and playing time (free, no key) turned into how much of
each team is missing.

For every team and week: the share of its regular snaps listed Out (counts 1) or Doubtful
(counts 0.75) on the final injury report of the week. A player's share is his average over
his last 6 games before that week, so it only uses what was known before kickoff. A starting
quarterback out is counted on its own.

Past seasons are worked out once and saved in data/injuries.csv. The current season is
refreshed every run, since a new report comes out every week.
Sources: https://github.com/nflverse/nflverse-data (injuries and snap_counts releases).
"""
from __future__ import annotations

import re
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://github.com/nflverse/nflverse-data/releases/download"
FIRST_SEASON = 2012          # snap counts start here
LOOK = 6                     # games of playing time that set a player's share
COLS = ["season", "week", "team", "qb_out", "off_out", "def_out"]
REPORTED = "*"               # a row with this team marks a week whose report is out
TEAMS = {"STL": "LA", "SD": "LAC", "OAK": "LV", "LAR": "LA", "JAC": "JAX", "WSH": "WAS", "ARZ": "ARI",
         "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}


def _norm(n) -> str:
    n = str(n).lower()
    n = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", n)
    return re.sub(r"[^a-z]", "", n)


def _get_csv(kind: str, season: int) -> pd.DataFrame | None:
    url = f"{BASE}/{kind}/{kind}_{season}.csv"
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return pd.read_csv(BytesIO(r.read()), low_memory=False)
        except Exception:  # missing season or network trouble: try again, then give up
            continue
    return None


def team_weeks(inj: pd.DataFrame, snaps: pd.DataFrame, look: int = LOOK) -> pd.DataFrame:
    """One row per team and week with anyone Out or Doubtful, plus a REPORTED row per week."""
    sn = snaps.copy()
    sn["team"] = sn.team.replace(TEAMS)
    sn["key"] = sn.player.map(_norm)
    sn["t"] = sn.season * 100 + sn.week
    sn["off"] = pd.to_numeric(sn.offense_pct, errors="coerce").fillna(0.0)
    sn["deff"] = pd.to_numeric(sn.defense_pct, errors="coerce").fillna(0.0)
    by = {k: v.sort_values("t") for k, v in sn[["team", "key", "t", "off", "deff"]].groupby(["team", "key"])}
    iq = inj.copy()
    iq["team"] = iq.team.replace(TEAMS)
    iq["key"] = iq.full_name.map(_norm)
    iq["t"] = iq.season * 100 + iq.week
    weeks = iq[["season", "week"]].drop_duplicates()
    iq["w"] = iq.report_status.map({"Out": 1.0, "Doubtful": 0.75}).fillna(0.0)
    iq = iq[iq.w > 0]
    off_imp, def_imp = [], []
    for r in iq.itertuples(index=False):
        h = by.get((r.team, r.key))
        prev = h[(h.t < r.t) & (h.t >= r.t - 200)].tail(look) if h is not None else None
        off_imp.append(float(prev.off.mean()) if prev is not None and len(prev) else 0.0)
        def_imp.append(float(prev.deff.mean()) if prev is not None and len(prev) else 0.0)
    iq["off_imp"] = off_imp
    iq["def_imp"] = def_imp
    isqb = iq.position.eq("QB").to_numpy()
    iq["qb_out"] = np.where(isqb, iq.w * (iq.off_imp >= 0.5), 0.0)
    iq["off_out"] = np.where(isqb, 0.0, iq.w * iq.off_imp)
    iq["def_out"] = iq.w * iq.def_imp
    tw = iq.groupby(["season", "week", "team"])[["qb_out", "off_out", "def_out"]].sum().reset_index()
    mark = weeks.assign(team=REPORTED, qb_out=0.0, off_out=0.0, def_out=0.0)
    out = pd.concat([tw, mark], ignore_index=True)
    out[["season", "week"]] = out[["season", "week"]].astype(int)
    return out[COLS].sort_values(["season", "week", "team"]).reset_index(drop=True)


def load_cache(path: Path) -> pd.DataFrame:
    if path.exists():
        c = pd.read_csv(path)
        if set(COLS) <= set(c.columns):
            return c[COLS]
    return pd.DataFrame(columns=COLS)


def update(path: Path, season_now: int, log=print, keep: dict | None = None) -> pd.DataFrame:
    """Work out any missing past season and refresh the current one. Keeps what it has if a
    download fails, so a bad day at the source never stops a run. keep: gets the current
    season's raw report (the starting-QB guess reads it)."""
    cache = load_cache(path)
    have = set(pd.to_numeric(cache.season, errors="coerce").dropna().astype(int))
    todo = [s for s in range(FIRST_SEASON, season_now + 1) if s not in have or s == season_now]
    snaps: dict[int, pd.DataFrame | None] = {}
    done = []
    for s in todo:
        inj = _get_csv("injuries", s)
        if inj is None:
            log(f"injuries: no {s} report file, keeping what we have")
            continue
        inj["season"] = s
        if keep is not None and s == season_now:
            keep[s] = inj
        for y in (s - 2, s - 1, s):  # a player's share can come from up to two seasons back
            if y >= FIRST_SEASON and y not in snaps:
                snaps[y] = _get_csv("snap_counts", y)
        sn = [snaps[y] for y in (s - 2, s - 1, s) if snaps.get(y) is not None]
        if not sn:
            log(f"injuries: no playing time for {s}, keeping what we have")
            continue
        tw = team_weeks(inj, pd.concat(sn, ignore_index=True))
        cache = pd.concat([cache[cache.season != s], tw], ignore_index=True)
        done.append(s)
    if done:
        cache = cache.sort_values(["season", "week", "team"]).reset_index(drop=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        cache.to_csv(path, index=False, float_format="%.4f")
    last = cache[cache.season == season_now]
    log(f"injuries: refreshed {done or 'nothing'}; {season_now} reports through week "
        f"{int(last.week.max()) if len(last) else 0}")
    return cache


def attach(g: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Add each side's qb_out/off_out/def_out and the game totals the models use.

    From 2012 a team with nobody listed counts as 0. inj_known says whether that week's report
    was out yet (a game two weeks away has none)."""
    out = g.copy()
    t = table.copy()
    t[["season", "week"]] = t[["season", "week"]].astype(int)
    rep = set(zip(t.season[t.team == REPORTED], t.week[t.team == REPORTED]))
    tw = t[t.team != REPORTED].set_index(["season", "week", "team"])
    has = out.season >= FIRST_SEASON
    for side in ("home", "away"):
        k = pd.MultiIndex.from_arrays([out.season, out.week, out[side]])
        v = tw.reindex(k)
        for c in ("qb_out", "off_out", "def_out"):
            x = pd.Series(v[c].to_numpy(), index=out.index)
            out[f"{side}_{c}"] = x.where(~has, x.fillna(0.0))
    out["inj_known"] = [(s, w) in rep for s, w in zip(out.season, out.week)]
    out["inj_sum_off"] = out.home_off_out + out.away_off_out + 3 * (out.home_qb_out + out.away_qb_out)
    out["inj_sum_def"] = out.home_def_out + out.away_def_out
    return out
