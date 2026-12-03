"""Game-time weather for outdoor games, from Open-Meteo (free, no key).

Past games use the historical archive; games in the last week and upcoming
games use the forecast. Results are cached in data/weather.csv so each run
only asks for games it hasn't seen. Indoor games need no weather: 70 F, no
wind, no rain.

Open-Meteo's free tier is for non-commercial use, which fits Hourbook.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .places import STADIUMS

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
FIELDS = "temperature_2m,precipitation,wind_speed_10m"
FIRST_SEASON = 2010
CACHE_COLS = ["game_id", "temp_f", "wind_mph", "rain_mm", "source", "kickoff"]


def _get(url: str, params: dict, tries: int = 4) -> dict:
    q = f"{url}?{urllib.parse.urlencode(params)}"
    for i in range(tries):
        try:
            with urllib.request.urlopen(q, timeout=30) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                raise RuntimeError("rate limited") from e
            if i == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if i == tries - 1:
                raise
        time.sleep(2 * (i + 1))
    raise RuntimeError("unreachable")


def summarize(hourly: dict, kickoff: pd.Timestamp) -> tuple[float, float, float] | None:
    """Temperature at kickoff, strongest wind and total rain over the ~3.5 hours of play."""
    times = pd.to_datetime(hourly.get("time", []), utc=True)
    if len(times) == 0:
        return None
    df = pd.DataFrame({
        "t": times,
        "temp": pd.to_numeric(hourly.get("temperature_2m"), errors="coerce"),
        "rain": pd.to_numeric(hourly.get("precipitation"), errors="coerce"),
        "wind": pd.to_numeric(hourly.get("wind_speed_10m"), errors="coerce"),
    })
    k = kickoff.floor("h")
    win = df[(df.t >= k) & (df.t <= k + pd.Timedelta(hours=3))]
    if win.empty or win.temp.isna().all():
        return None
    return float(win.temp.iloc[0]), float(win.wind.max()), float(win.rain.sum())


def fetch_one(lat: float, lon: float, kickoff: pd.Timestamp, now: pd.Timestamp):
    start = kickoff.strftime("%Y-%m-%d")
    end = (kickoff + pd.Timedelta(hours=5)).strftime("%Y-%m-%d")
    base = {"latitude": lat, "longitude": lon, "hourly": FIELDS, "timezone": "GMT",
            "temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "precipitation_unit": "mm"}
    if kickoff < now - pd.Timedelta(days=7):
        js = _get(ARCHIVE, {**base, "start_date": start, "end_date": end})
        src = "archive"
    else:
        js = _get(FORECAST, {**base, "start_date": start, "end_date": end})
        src = "forecast"
    s = summarize(js.get("hourly", {}), kickoff)
    return (s, src) if s else (None, src)


def load_cache(path: Path) -> pd.DataFrame:
    if path.exists():
        c = pd.read_csv(path)
        if set(CACHE_COLS) <= set(c.columns):
            return c[CACHE_COLS]
    return pd.DataFrame(columns=CACHE_COLS)


def update(g: pd.DataFrame, path: Path, max_calls: int = 3000, pause: float = 0.12,
           now: pd.Timestamp | None = None, log=print, minutes: float = 12.0) -> pd.DataFrame:
    """Fetch weather for outdoor games missing from the cache (and refresh forecasts).

    Stops after `minutes` so a run always has time to save. Years of history fill in
    over the first few runs, newest games first."""
    now = now or pd.Timestamp.now(tz="UTC")
    t0 = time.monotonic()
    cache = load_cache(path)
    have = dict(zip(cache.game_id, cache.source))
    horizon = now + pd.Timedelta(days=15)
    todo = g[(~g.indoor) & (g.season >= FIRST_SEASON) & (g.kickoff <= horizon)].copy()

    def needs(row) -> bool:
        src = have.get(row.game_id)
        if src is None:
            return True
        # Forecasts get refreshed until the game is a week old, then swapped for the archive.
        return src == "forecast"

    todo = todo[[needs(r) for r in todo.itertuples(index=False)]]
    # Upcoming games first, then most recent history backwards.
    todo = todo.sort_values("kickoff", ascending=False)
    rows, calls, misses = [], 0, 0
    for r in todo.itertuples(index=False):
        if calls >= max_calls or time.monotonic() - t0 > minutes * 60:
            break
        place = STADIUMS.get(r.stadium_id)
        if not place:
            continue
        try:
            calls += 1
            s, src = fetch_one(place[0], place[1], r.kickoff, now)
        except RuntimeError as e:
            log(f"weather: stopped early ({e}) after {calls} calls")
            break
        except Exception as e:  # network trouble: keep what we have
            misses += 1
            if misses > 20:
                log(f"weather: too many errors, stopping ({type(e).__name__})")
                break
            continue
        if s:
            rows.append({"game_id": r.game_id, "temp_f": round(s[0], 1), "wind_mph": round(s[1], 1),
                         "rain_mm": round(s[2], 2), "source": src, "kickoff": r.kickoff.isoformat()})
        time.sleep(pause)
    if rows:
        new = pd.DataFrame(rows)
        cache = pd.concat([cache[~cache.game_id.isin(new.game_id)], new], ignore_index=True)
        cache = cache.sort_values("kickoff").reset_index(drop=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        cache.to_csv(path, index=False)
    log(f"weather: {calls} calls, {len(rows)} games added or refreshed, {len(todo) - len(rows)} still to fetch")
    return cache


def attach(g: pd.DataFrame, cache: pd.DataFrame) -> pd.DataFrame:
    """Add temp_f, wind_mph, rain_mm. Indoors: 70 F, calm, dry. Outdoors with no
    fetched weather: the file's own temp/wind where given, rain unknown (NaN)."""
    out = g.copy()
    c = cache.set_index("game_id")
    out["temp_f"] = out.game_id.map(c.temp_f) if len(c) else np.nan
    out["wind_mph"] = out.game_id.map(c.wind_mph) if len(c) else np.nan
    out["rain_mm"] = out.game_id.map(c.rain_mm) if len(c) else np.nan
    out["temp_f"] = out.temp_f.fillna(pd.to_numeric(out.temp, errors="coerce"))
    out["wind_mph"] = out.wind_mph.fillna(pd.to_numeric(out.wind, errors="coerce"))
    out.loc[out.indoor, ["temp_f", "wind_mph", "rain_mm"]] = [70.0, 0.0, 0.0]
    return out
