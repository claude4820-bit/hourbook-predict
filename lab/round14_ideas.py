"""Sixth round: three classic ideas, one at a time, against the current setup.
- Wind hurts passing teams more (wind x how often both teams pass) for over/under.
- Teams that play home games under a roof, outdoors in the cold: over/under and spread.
- Cold hurts high-scoring matchups more (cold x the line) for over/under."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab import bakeoff as B  # noqa: E402
from lab.round7_check import boot  # noqa: E402

f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
# Which teams play home games under a roof, each season (most of their home games).
home = f[~f.neutral].groupby(["season", "home"]).indoor.mean().gt(0.5)
roof = {(s, t): v for (s, t), v in home.items()}
out = ~f.indoor
cold = out & (f.v_temp <= 40)
f["away_roof_cold"] = (cold & np.array([roof.get((s, t), False) for s, t in zip(f.season, f.away)])).astype(float)
f["home_roof_cold"] = (cold & np.array([roof.get((s, t), False) for s, t in zip(f.season, f.home)])).astype(float)
f["roof_cold_any"] = f.away_roof_cold + f.home_roof_cold
f["roof_cold_diff"] = f.home_roof_cold - f.away_roof_cold
pr = f.pass_rate_sum_h8 - f.pass_rate_sum_h8.mean()
f["wind_x_pass"] = (f.v_wind.fillna(0) * pr).where(out, 0.0)
f["cold_x_line"] = (f.v_cold.fillna(0) * (f.total_line - 44)).where(out, 0.0)
print("games with a roof team in the cold:", int((f.roof_cold_any > 0).sum()))
TOT = ["v_temp", "v_cold", "v_wind", "v_windy", "v_dome", "inj_sum_off", "inj_sum_def",
       "rt_pts_total_120", "rt_pts_total_300", "total_line"]
PLAN = [("totals", TOT, "wind x passing", ["wind_x_pass"]),
        ("totals", TOT, "roof team in the cold", ["roof_cold_any"]),
        ("totals", TOT, "cold x line", ["cold_x_line"]),
        ("spread", [], "roof team in the cold", ["roof_cold_diff"])]
for q, base, name, add in PLAN:
    d = B.question(f, q)
    pb = B.m_logit(base, ridge=1000, weekly=True)(d) if base else pd.Series(0.5, index=d.index)
    pn = B.m_logit(base + add, ridge=1000, weekly=True)(d)
    x = d.assign(pb=pb, pn=pn)
    x = x[x.pb.notna() & x.pn.notna()]
    x["diff"] = (B.ll(x.y.to_numpy(), x.pb.to_numpy()) - B.ll(x.y.to_numpy(), x.pn.to_numpy())) * 100
    parts = []
    for w, s in (("2014-22", B.DEV), ("2023 on", B.HOLD)):
        z = x[x.season.isin(s)]
        r = boot(z["diff"], z.K)
        up = int((z.groupby("season")["diff"].mean() > 0).sum())
        parts.append(f"{w} {r['mean']:+.3f} (p {r['p_not_better']:.2f}, {up}/{z.season.nunique()})")
    extra = ""
    if "roof" in name:
        col = "roof_cold_any" if q == "totals" else "away_roof_cold"
        z = x[x[col] > 0]
        extra = f" | rate when it applies: {z.y.mean():.3f} over {len(z)} games"
    print(f"{q:7s} {name:24s} " + "  ".join(parts) + extra, flush=True)
