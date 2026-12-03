"""Seventh round, part two: should recent seasons count more when the over/under model trains?
And is the shipped model's chance of an over calibrated?"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lab import bakeoff as B  # noqa: E402
from lab.round7_check import boot  # noqa: E402
from hbpredict.model import Logit  # noqa: E402

f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
TOT = ["v_temp", "v_cold", "v_wind", "v_windy", "v_dome", "inj_sum_off", "inj_sum_def",
       "rt_pts_total_120", "rt_pts_total_300", "total_line"]
d = B.question(f, "totals")


def m_recent(cols, half_life, ridge=1000.0):
    def run(d):
        out = pd.Series(np.nan, index=d.index)
        for k in sorted(d.K[d.season.isin(B.TEST)].unique()):
            tr, te = d.K < k, d.K == k
            s_now = d.season[te].iloc[0]
            cs = [c for c in cols if d.loc[tr, c].notna().mean() > 0.5]
            w = 0.5 ** ((s_now - d.season[tr]).to_numpy(float) / half_life)
            w = w / w.mean()
            mdl = Logit(cs, ridge=ridge).fit(d[tr], d.y[tr].to_numpy(), w=w, offset=d.m[tr].to_numpy())
            out[te] = mdl.predict(d[te], offset=d.m[te].to_numpy())
        return out
    return run


pb = B.m_logit(TOT, ridge=1000, weekly=True)(d)
x0 = d.assign(p=pb)
x0 = x0[x0.p.notna() & x0.season.isin(B.TEST)]
bins = [0, .47, .49, .51, .53, 1]
x0["bin"] = pd.cut(x0.p, bins)
print("CAL", x0.groupby("bin", observed=True).agg(n=("y", "size"), p=("p", "mean"), over=("y", "mean")).round(3).to_string())
lo = np.log(x0.p / (1 - x0.p)) - x0.m
fit = Logit(["nudge"], ridge=0.0).fit(pd.DataFrame({"nudge": lo}), x0.y.to_numpy(), offset=x0.m.to_numpy())
print("CAL slope on the model's nudge (1 = right size):", round(fit.coef[1] / lo.std(), 2))
for hl in (3, 5, 8):
    pn = m_recent(TOT, hl)(d)
    x = d.assign(pb=pb, pn=pn)
    x = x[x.pb.notna() & x.pn.notna()]
    x["diff"] = (B.ll(x.y.to_numpy(), x.pb.to_numpy()) - B.ll(x.y.to_numpy(), x.pn.to_numpy())) * 100
    parts = []
    for wn, s in (("2014-22", B.DEV), ("2023 on", B.HOLD)):
        z = x[x.season.isin(s)]
        r = boot(z["diff"], z.K)
        up = int((z.groupby("season")["diff"].mean() > 0).sum())
        parts.append(f"{wn} {r['mean']:+.3f} (p {r['p_not_better']:.2f}, {up}/{z.season.nunique()})")
    print(f"RESULT half-life {hl} seasons  " + "  ".join(parts), flush=True)
