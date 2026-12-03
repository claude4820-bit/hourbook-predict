"""Who starts at quarterback, guessed before kickoff (free nflverse data, no key).

The closing line knows the starter, because the inactive list comes out 90 minutes before
kickoff. Before that, this guess: a team has a new starter if last game's starter is listed
Out or Doubtful on this week's injury report, or if the latest depth chart lists someone else
first at quarterback who isn't himself Out or Doubtful. In 2025-26, three hours before kickoff,
it caught 106 of 121 starter changes, and 106 of its 124 flags were right (reports/METHODS.md).

The guess feeds a trial over/under model that is logged next to the real call (it has no say
yet), and log/starters.csv keeps every guess, frozen at kickoff and checked once the game is
played, so the guess builds its own record.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .injuries import BASE, TEAMS

COLS = ["game_id", "kickoff", "team", "side", "last_starter", "depth_chart_qb1", "listed", "new",
        "why", "first_made_at", "first_new", "made_at", "actual_new", "checked_at"]
DC_COLS = ["dt", "team", "player_name", "gsis_id", "pos_abb", "pos_rank"]


def depth_chart_qb1(season: int, log=print, chunk: int = 20000) -> pd.DataFrame:
    """The quarterback listed first for each team in the newest depth chart.

    The season file holds a snapshot a day, newest first, so reading stops once all teams
    are in and the rows are two days older than the newest (no need for the whole file)."""
    url = f"{BASE}/depth_charts/depth_charts_{season}.csv"
    found: dict[str, dict] = {}
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            newest = None
            for part in pd.read_csv(r, usecols=DC_COLS, chunksize=chunk, low_memory=False):
                part = part.assign(dt=pd.to_datetime(part.dt, utc=True, errors="coerce"))
                newest = part.dt.max() if newest is None else max(newest, part.dt.max())
                qb = part[(part.pos_abb == "QB") & (pd.to_numeric(part.pos_rank, errors="coerce") == 1)]
                for z in qb.itertuples(index=False):
                    t = TEAMS.get(z.team, z.team)
                    if t not in found or z.dt > found[t]["dt"]:
                        found[t] = {"team": t, "gsis_id": z.gsis_id, "name": z.player_name, "dt": z.dt}
                if len(found) >= 32 and part.dt.min() < newest - pd.Timedelta(days=2):
                    break
    except Exception as e:  # no file yet or network trouble: guess from the injury report alone
        log(f"starters: no depth chart ({type(e).__name__})")
        return pd.DataFrame(columns=["team", "gsis_id", "name", "dt"])
    return pd.DataFrame(list(found.values()), columns=["team", "gsis_id", "name", "dt"])


def last_starters(ctx: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """team -> (gsis id, name) of the quarterback who started its last played game."""
    out: dict[str, tuple[str, str]] = {}
    for r in ctx[ctx.played].sort_values("kickoff").itertuples(index=False):
        for s in ("home", "away"):
            q = getattr(r, f"{s}_qb_id")
            if isinstance(q, str):
                name = getattr(r, f"{s}_qb_name", None)
                out[getattr(r, s)] = (q, name if isinstance(name, str) else q)
    return out


def listed(report: pd.DataFrame | None, season: int, week: int) -> dict[tuple[str, str], str]:
    """(team, gsis id) -> Out/Doubtful for that week's report."""
    if report is None or not len(report) or "gsis_id" not in report:
        return {}
    r = report[(report.season == season) & (report.week == week) & report.report_status.isin(["Out", "Doubtful"])]
    return {(TEAMS.get(t, t), g): s for t, g, s in zip(r.team, r.gsis_id, r.report_status)}


def guess(ctx: pd.DataFrame, now: pd.Timestamp, report: pd.DataFrame | None, dc: pd.DataFrame | None,
          days: int = 8) -> pd.DataFrame:
    """One row per side of every game in the next `days` days."""
    up = ctx[(~ctx.played) & (ctx.kickoff > now) & (ctx.kickoff < now + pd.Timedelta(days=days))]
    last = last_starters(ctx)
    qb1 = {} if dc is None or not len(dc) else {r.team: (r.gsis_id, r.name) for r in dc.itertuples(index=False)}
    rows = []
    for r in up.itertuples(index=False):
        out = listed(report, int(r.season), int(r.week))
        for s in ("home", "away"):
            team = getattr(r, s)
            lid, lname = last.get(team, (None, None))
            did, dname = qb1.get(team, (None, None))
            st = out.get((team, lid)) if lid else None
            p1 = st is not None
            p2 = bool(did and lid and did != lid and (team, did) not in out)
            if p1 and p2:
                why = f"{lname} is listed {st} and the depth chart has {dname} first"
            elif p1:
                why = f"{lname} is listed {st}"
            elif p2:
                why = f"the depth chart has {dname} first; {lname} started last game"
            elif lname:
                why = f"{lname} expected to start"
            else:
                why = "no starter on record"
            rows.append({"game_id": r.game_id, "kickoff": r.kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"), "team": team,
                         "side": s, "last_starter": lname, "depth_chart_qb1": dname, "listed": st,
                         "new": int(p1 or p2), "why": why})
    return pd.DataFrame(rows, columns=["game_id", "kickoff", "team", "side", "last_starter", "depth_chart_qb1",
                                       "listed", "new", "why"])


def by_game(g: pd.DataFrame) -> dict[str, dict]:
    """game_id -> {"home": row, "away": row} from guess()."""
    out: dict[str, dict] = {}
    for r in g.to_dict("records"):
        out.setdefault(r["game_id"], {})[r["side"]] = r
    return out


def record(path: Path, g: pd.DataFrame, ctx: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Keep each guess in log/starters.csv: updated until kickoff, then frozen, then checked
    against who actually started once the game is played."""
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    log = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=COLS)
    for c in COLS:
        if c not in log:
            log[c] = np.nan
    log = log[COLS].astype(object)
    idx = {(a, b): i for i, (a, b) in enumerate(zip(log.game_id, log.side))}
    add = []
    for r in g.to_dict("records"):
        if pd.Timestamp(r["kickoff"]) <= now:
            continue
        k = (r["game_id"], r["side"])
        if k in idx:
            i = log.index[idx[k]]
            for c in ("last_starter", "depth_chart_qb1", "listed", "new", "why"):
                log.at[i, c] = r[c]
            log.at[i, "made_at"] = stamp
        else:
            add.append({**r, "first_made_at": stamp, "first_new": r["new"], "made_at": stamp})
    if add:
        log = pd.concat([log, pd.DataFrame(add, columns=COLS)], ignore_index=True) if len(log) else pd.DataFrame(add, columns=COLS)
    games = ctx.set_index("game_id")
    for i, r in log.iterrows():
        if isinstance(r.checked_at, str) and r.checked_at or r.game_id not in games.index:
            continue
        gm = games.loc[r.game_id]
        if bool(gm.played) and isinstance(gm.get(f"{r.side}_qb_id"), str):
            log.at[i, "actual_new"] = int(gm[f"{r.side}_qb_new"])
            log.at[i, "checked_at"] = stamp
    log = log.sort_values(["kickoff", "game_id", "side"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(path, index=False)
    return log


def scorecard(log: pd.DataFrame) -> dict:
    """How the frozen guesses did: changes caught and flags that were right."""
    d = log[pd.to_numeric(log.actual_new, errors="coerce").notna()]
    if d.empty:
        return {"checked": 0}
    a = pd.to_numeric(d.actual_new).astype(int)
    n = pd.to_numeric(d.new).astype(int)
    return {"checked": int(len(d)), "changes": int(a.sum()), "caught": int(((a == 1) & (n == 1)).sum()),
            "flagged": int(n.sum()), "flags_right": int(((a == 1) & (n == 1)).sum())}
