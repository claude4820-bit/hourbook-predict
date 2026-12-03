"""Second round, 4: more ideas, one at a time, each added to the current setup for its question
and scored game for game against it (weekly refits, block bootstrap by week).
Spread's current setup is the line itself (a coin flip); over/under's is the shipped model."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab import bakeoff as B  # noqa: E402
from lab.round7_check import boot  # noqa: E402

f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
f["v_home_dog"] = (f.spread_line < 0).astype(float)
f["v_key3"] = f.spread_line.abs().isin([3.0]).astype(float)
f["v_key7"] = f.spread_line.abs().isin([7.0]).astype(float)
f["v_hook"] = (f.spread_line.abs() % 1 == 0.5).astype(float)
f["v_big_fav"] = (f.spread_line.abs() >= 10).astype(float)
f["v_early"] = (f.week <= 4).astype(float)
f["v_ml_vs_spread"] = f.v_line - 0.15 * f.spread_line  # rough; the ridge refits the mix
TOT = ["v_temp", "v_cold", "v_wind", "v_windy", "v_dome", "inj_sum_off", "inj_sum_def",
       "rt_pts_total_120", "rt_pts_total_300", "total_line"]
IDEAS = {
    "spread": {
        "win chance vs spread (market structure)": ["v_line", "spread_line"],
        "home underdog": ["v_home_dog"],
        "key numbers 3 and 7, half points": ["v_key3", "v_key7", "v_hook", "spread_line"],
        "big favourites (10+)": ["v_big_fav", "v_spread_abs"],
        "new starting QB": ["v_qb_change", "v_qb_new_any"],
    },
    "totals": {
        "spread size (blowouts)": ["v_spread_abs"],
        "first four weeks": ["v_early"],
        "home underdog": ["v_home_dog"],
    },
}
out = {}
for q, ideas in IDEAS.items():
    d = B.question(f, q)
    base = TOT if q == "totals" else []
    pb = B.m_logit(base, ridge=1000, weekly=True)(d) if base else pd.Series(0.5, index=d.index)
    out[q] = {}
    for name, cols in ideas.items():
        pn = B.m_logit(base + cols, ridge=1000, weekly=True)(d)
        x = d.assign(pb=pb, pn=pn)
        x = x[x.pb.notna() & x.pn.notna()]
        x["diff"] = (B.ll(x.y.to_numpy(), x.pb.to_numpy()) - B.ll(x.y.to_numpy(), x.pn.to_numpy())) * 100
        res = {}
        for w, s in (("2014-22", B.DEV), ("2023 on", B.HOLD)):
            z = x[x.season.isin(s)]
            r = boot(z["diff"], z.K)
            r["seasons_up"] = int((z.groupby("season")["diff"].mean() > 0).sum()); r["seasons"] = int(z.season.nunique())
            res[w] = r
        out[q][name] = res
        a, b = res["2014-22"], res["2023 on"]
        print(f"{q:7s} {name:40s} 2014-22 {a['mean']:+.3f} (p {a['p_not_better']:.2f}, {a['seasons_up']}/{a['seasons']})  "
              f"2023 on {b['mean']:+.3f} (p {b['p_not_better']:.2f}, {b['seasons_up']}/{b['seasons']})", flush=True)
json.dump(out, open(ROOT / "lab/cache/round11.json", "w"), indent=1)
