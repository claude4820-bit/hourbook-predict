"""Second round, 1: are the chances calibrated? When the brain or the line says 60%, does it
happen about 60% of the time? Checks the line (2008 on), the live brain (2023 on) and the totals
model, and whether an honest recalibration (fit on earlier seasons only) would help."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab import bakeoff as B  # noqa: E402

f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
d = B.question(f, "ml")
d["mk"] = B.sig(d.m)
cur = pd.read_csv(ROOT / "reports/replay.csv.gz")
BINS = [0, .2, .3, .4, .5, .6, .7, .8, 1.0]


def table(p, y, label):
    b = pd.cut(p, BINS, include_lowest=True)
    t = pd.DataFrame({"p": p, "y": y, "b": b}).groupby("b", observed=True).agg(n=("y", "size"), said=("p", "mean"), happened=("y", "mean"))
    print(f"\n{label} (n={len(p)}): said -> happened")
    for k, r in t.iterrows():
        print(f"  {str(k):14s} n={int(r.n):5d}  {r.said:.3f} -> {r.happened:.3f}  ({(r.happened - r.said) * 100:+.1f} pts)")


table(d.mk.to_numpy(), d.y.to_numpy(), "Closing line, who wins, 2008 on")
# Favourite-longshot check on the line: one parameter, a slope on the log-odds, fit on earlier seasons.
out = []
for s in B.TEST:
    tr, te = d.season < s, d.season == s
    from hbpredict.model import Logit
    x = d.assign(mm=d.m)
    mdl = Logit(["mm"], ridge=0.0, intercept=True).fit(x[tr], x.y[tr].to_numpy())
    out.append(pd.Series(mdl.predict(x[te]), index=x.index[te]))
pr = pd.concat(out)
for name, seasons in (("2014-22", B.DEV), ("2023 on", B.HOLD)):
    r = B.score(d, pr.reindex(d.index), seasons)
    print(f"recalibrated line {name}: gain {r['gain']:+.3f} ± {r['se']:.3f} ({r['seasons_up']}/{r['seasons']})")
b = cur[cur.question == "moneyline"].dropna(subset=["brain"])
table(b.brain.astype(float).to_numpy(), b.y.astype(float).to_numpy(), "Live brain, who wins, 2023 on")
table(B.sig(b.m.astype(float)).to_numpy(), b.y.astype(float).to_numpy(), "Line on the same games")
t = pd.read_csv(ROOT / "reports/totals_replay.csv.gz") if (ROOT / "reports/totals_replay.csv.gz").exists() else None
if t is not None:
    table(t.p.to_numpy(), t.y.to_numpy(), "Totals model, over, 2023 on")
