"""Seventh round, part three: does the over/under model's edge come from its over calls or its
under calls? Win rates at the usual -110 price, by window."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lab import bakeoff as B  # noqa: E402

f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
TOT = ["v_temp", "v_cold", "v_wind", "v_windy", "v_dome", "inj_sum_off", "inj_sum_def",
       "rt_pts_total_120", "rt_pts_total_300", "total_line"]
d = B.question(f, "totals")
d = d.assign(p=B.m_logit(TOT, ridge=1000, weekly=True)(d))
d = d[d.p.notna() & d.season.isin(B.TEST)]
d["push"] = (d.points == d.total_line) if "points" in d else False
for wn, s in (("2014-22", B.DEV), ("2023 on", B.HOLD), ("2014 on", B.TEST)):
    z = d[d.season.isin(s)]
    for side, sel, won in (("over", z.p > 0.5, z.y == 1), ("under", z.p < 0.5, z.y == 0)):
        for edge in (0.0, 0.02, 0.03):
            m = sel & ((z.p - 0.5).abs() >= edge)
            n, w = int(m.sum()), int((won & m).sum())
            roi = (w * (100 / 110) - (n - w)) / max(n, 1)
            by = z[m].assign(win=won[m]).groupby("season").win.mean()
            print(f"{wn} {side:5s} edge {edge:.2f}: {w}/{n} = {w / max(n, 1):.3f}  roi {roi:+.3f}  seasons above 52.4%: {(by > 0.524).sum()}/{len(by)}")
