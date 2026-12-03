"""Seventh round: classic schedule spots for the over/under. Each added alone to the shipped
model (weather, injuries, scoring ratings), refit every week, scored game for game."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402
from lab import bakeoff as B  # noqa: E402
from lab.round7_check import boot  # noqa: E402

f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
TOT = ["v_temp", "v_cold", "v_wind", "v_windy", "v_dome", "inj_sum_off", "inj_sum_def",
       "rt_pts_total_120", "rt_pts_total_300", "total_line"]
d = B.question(f, "totals")
IDEAS = {"division game": ["v_division"], "night game (prime time)": ["v_primetime"],
         "week 13 on": ["v_late_season"], "playoff game": ["v_playoff"],
         "short week (Thursday)": ["v_short_week"], "Denver altitude": ["v_altitude"],
         "both teams off a bye": ["v_home_off_bye", "v_away_off_bye"]}
for name, cols in IDEAS.items():
    on = d[cols[0]].fillna(0) != 0
    print(f"{name}: {int(on.sum())} games, over {d.y[on].mean():.3f} (all {d.y.mean():.3f})", flush=True)
pb = B.m_logit(TOT, ridge=1000, weekly=True)(d)
for name, add in IDEAS.items():
    pn = B.m_logit(TOT + add, ridge=1000, weekly=True)(d)
    x = d.assign(pb=pb, pn=pn)
    x = x[x.pb.notna() & x.pn.notna()]
    x["diff"] = (B.ll(x.y.to_numpy(), x.pb.to_numpy()) - B.ll(x.y.to_numpy(), x.pn.to_numpy())) * 100
    parts = []
    for wn, s in (("2014-22", B.DEV), ("2023 on", B.HOLD)):
        z = x[x.season.isin(s)]
        r = boot(z["diff"], z.K)
        up = int((z.groupby("season")["diff"].mean() > 0).sum())
        parts.append(f"{wn} {r['mean']:+.3f} (p {r['p_not_better']:.2f}, {up}/{z.season.nunique()})")
    print(f"RESULT {name:26s} " + "  ".join(parts), flush=True)
