"""Kalshi prices for the asked games, read-only, from Kalshi's public market data.

Kalshi lists an NFL "who wins" event per game (series KXNFLGAME, tickers like
KXNFLGAME-26DEC03KCLA-KC). Each run saves the current price for each asked
upcoming game (next 8 days) to log/markets.csv, so over the days before kickoff we can see how the
price moved. Football history on Kalshi is short, so this is tracked going
forward: once enough games are logged, the backtest can test it as a variable.

Nothing here can trade: it only reads public prices, no account or key.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASES = ["https://external-api.kalshi.com/trade-api/v2", "https://api.elections.kalshi.com/trade-api/v2"]
SERIES = "KXNFLGAME"
CODES = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS", "LVR": "LV", "KAN": "KC", "GNB": "GB",
         "NWE": "NE", "NOR": "NO", "SFO": "SF", "TAM": "TB", "LA": "LA"}
MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
MARKET_COLS = ["at", "game_id", "kickoff", "home", "away", "kalshi_home", "kalshi_volume",
               "spread_line", "total_line", "line_home"]


def _get(path: str, params: dict) -> dict:
    last = None
    for base in BASES:
        try:
            q = f"{base}{path}?{urllib.parse.urlencode(params)}"
            req = urllib.request.Request(q, headers={"Accept": "application/json", "User-Agent": "hourbook-predict"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode())
        except Exception as e:  # try the other address
            last = e
    raise RuntimeError(f"Kalshi not reachable ({type(last).__name__})")


def open_markets(max_pages: int = 10) -> list[dict]:
    out, cursor = [], ""
    for _ in range(max_pages):
        params = {"series_ticker": SERIES, "status": "open", "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        js = _get("/markets", params)
        out += js.get("markets", []) or []
        cursor = js.get("cursor") or ""
        if not cursor:
            break
    return out


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def price(m: dict) -> float | None:
    """Mid of bid and ask when both are there, else the last trade (dollars = chance)."""
    bid, ask = _f(m.get("yes_bid_dollars")), _f(m.get("yes_ask_dollars"))
    if bid is not None and ask is not None and 0 < ask <= 1 and ask >= bid:
        return (bid + ask) / 2
    last = _f(m.get("last_price_dollars"))
    return last if last and 0 < last < 1 else None


def by_game(markets: list[dict]) -> dict[tuple, dict]:
    """(gameday 'YYYY-MM-DD', frozenset of team codes) -> {team: price, 'volume': n}."""
    events: dict[str, dict] = {}
    for m in markets:
        ev = m.get("event_ticker") or ""
        tk = m.get("ticker") or ""
        mm = re.match(rf"^{SERIES}-(\d\d)([A-Z]{{3}})(\d\d)[A-Z]+-([A-Z]{{2,4}})$", tk)
        if not mm:
            continue
        yy, mon, dd, team = mm.groups()
        if mon not in MONTHS:
            continue
        day = f"20{yy}-{MONTHS[mon]:02d}-{dd}"
        team = CODES.get(team, team)
        e = events.setdefault(ev, {"day": day, "teams": {}, "volume": 0.0})
        p = price(m)
        if p is not None:
            e["teams"][team] = p
        e["volume"] += _f(m.get("volume_fp")) or 0.0
    out = {}
    for e in events.values():
        if len(e["teams"]) == 2:
            out[(e["day"], frozenset(e["teams"]))] = {**e["teams"], "volume": e["volume"]}
    return out


def home_chance(entry: dict, home: str, away: str) -> float | None:
    h, a = entry.get(home), entry.get(away)
    if h is None or a is None or h + a <= 0:
        return None
    return h / (h + a)  # take out the overround


KEEP_EVERY = pd.Timedelta(hours=6)


def snapshot(ctx: pd.DataFrame, root: Path, now: pd.Timestamp, log=print, days: int = 8) -> dict[str, float]:
    """Save prices for every game in the next `days` days (one Kalshi call covers
    them all). A row is kept when a price moved, every 6 hours, and in the last
    3 hours before kickoff, so the log shows how prices moved without growing
    too fast. Returns game_id -> Kalshi home chance for this run."""
    up = ctx[(~ctx.played) & (ctx.kickoff > now) & (ctx.kickoff < now + pd.Timedelta(days=days))]
    found = {}
    try:
        table = by_game(open_markets())
    except Exception as e:
        log(f"kalshi: skipped ({e})")
        table = {}
    path = root / "log" / "markets.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=MARKET_COLS)
    last = {gid: d.iloc[-1] for gid, d in old.groupby("game_id")} if len(old) else {}
    rows = []
    for r in up.itertuples(index=False):
        entry = table.get((r.gameday, frozenset((r.home, r.away))))
        kh = home_chance(entry, r.home, r.away) if entry else None
        if kh is not None:
            found[r.game_id] = round(kh, 4)
        line_home = round(float(r.market_prob), 4) if pd.notna(r.market_prob) else None
        row = {
            "at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "game_id": r.game_id,
            "kickoff": r.kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"), "home": r.home, "away": r.away,
            "kalshi_home": None if kh is None else round(kh, 4),
            "kalshi_volume": None if not entry else round(entry["volume"]),
            "spread_line": r.spread_line, "total_line": r.total_line, "line_home": line_home,
        }
        prev = last.get(r.game_id)
        if prev is not None:
            moved = any(_moved(prev.get(c), row[c]) for c in ("kalshi_home", "line_home", "spread_line", "total_line"))
            stale = now - pd.Timestamp(prev["at"]) >= KEEP_EVERY
            final = r.kickoff - now <= pd.Timedelta(hours=3)
            if not (moved or stale or final):
                continue
        rows.append(row)
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = pd.DataFrame(rows, columns=MARKET_COLS)
        new = pd.concat([old, new], ignore_index=True) if len(old) else new
        new.to_csv(path, index=False)
    log(f"kalshi: {len(table)} open games listed, {len(found)} of {len(up)} upcoming games priced, {len(rows)} rows saved")
    return found


def _moved(a, b, tol: float = 0.004) -> bool:
    a_ok = a is not None and not (isinstance(a, float) and np.isnan(a))
    b_ok = b is not None and not (isinstance(b, float) and np.isnan(b))
    if a_ok != b_ok:
        return True
    return a_ok and abs(float(a) - float(b)) > tol


def moves(root: Path, game_id: str) -> dict | None:
    """First and latest saved Kalshi and line chances for a game."""
    path = root / "log" / "markets.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path)
    d = d[d.game_id == game_id]
    if d.empty:
        return None
    k = d.dropna(subset=["kalshi_home"])
    out = {"line_first": float(d.line_home.iloc[0]), "line_now": float(d.line_home.iloc[-1]),
           "since": str(d["at"].iloc[0])}
    if len(k):
        out.update({"kalshi_first": float(k.kalshi_home.iloc[0]), "kalshi_now": float(k.kalshi_home.iloc[-1]),
                    "kalshi_since": str(k["at"].iloc[0])})
    return out
