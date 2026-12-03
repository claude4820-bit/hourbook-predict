"""Sixth round: does rain or snow at kickoff help the over/under call? The gamebook's kickoff
weather text (nflverse play-by-play, pulled by lab/scripts/pull_weather_text.py) says whether it
was raining or snowing. Added to the shipped model one at a time, refit every week."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab import bakeoff as B  # noqa: E402
from lab.round7_check import boot  # noqa: E402

w = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/lab/wx/weather_text.csv")
t = w.weather.fillna("").str.lower()
maybe = t.str.contains(r"chance|possible|later|expected|forecast|\d+ ?%.*(rain|snow)", regex=True)
w["rain_any"] = t.str.contains(r"rain|shower|drizzle|storm", regex=True).astype(float)
w["snow_any"] = t.str.contains(r"snow|flurr|sleet", regex=True).astype(float)
w["rain_now"] = (w.rain_any.astype(bool) & ~maybe).astype(float)
w["snow_now"] = (w.snow_any.astype(bool) & ~maybe).astype(float)
f = pd.read_pickle(ROOT / "lab/cache/frame.pkl").merge(w[["game_id", "rain_any", "snow_any", "rain_now", "snow_now"]],
                                                      on="game_id", how="left")
f.index = range(len(f))
for c in ("rain_any", "snow_any", "rain_now", "snow_now"):
    f[c] = f[c].fillna(0.0).where(~f.indoor, 0.0)
TOT = ["v_temp", "v_cold", "v_wind", "v_windy", "v_dome", "inj_sum_off", "inj_sum_def",
       "rt_pts_total_120", "rt_pts_total_300", "total_line"]
d = B.question(f, "totals")
for c in ("rain_now", "snow_now"):
    z = d[d[c] == 1]
    print(f"{c}: {len(z)} games since 2008, over {z.y.mean():.3f}; line on those games {z.total_line.mean():.1f} vs {d.total_line.mean():.1f}")
pb = B.m_logit(TOT, ridge=1000, weekly=True)(d)
for name, add in (("rain or snow at kickoff", ["rain_now", "snow_now"]), ("rain or snow mentioned at all", ["rain_any", "snow_any"]),
                  ("snow only", ["snow_now"])):
    pn = B.m_logit(TOT + add, ridge=1000, weekly=True)(d)
    x = d.assign(pb=pb, pn=pn)
    x = x[x.pb.notna() & x.pn.notna()]
    x["diff"] = (B.ll(x.y.to_numpy(), x.pb.to_numpy()) - B.ll(x.y.to_numpy(), x.pn.to_numpy())) * 100
    parts = []
    for wn, s in (("2014-22", B.DEV), ("2023 on", B.HOLD), ("2014 on", B.TEST)):
        z = x[x.season.isin(s)]
        r = boot(z["diff"], z.K)
        up = int((z.groupby("season")["diff"].mean() > 0).sum())
        parts.append(f"{wn} {r['mean']:+.3f} (p {r['p_not_better']:.2f}, {up}/{z.season.nunique()})")
    print(f"{name:32s} " + "  ".join(parts), flush=True)
