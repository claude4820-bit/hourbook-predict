"""Second round, 2: add "new starting QB" to the totals model? The closing line knows the starter
(inactives are out 90 minutes before kickoff), so the replay uses the real starter. Live, a
pre-game guess from the depth chart and injury report gets 88% of changes with 85% precision
(2025-26, 3 hours before kickoff), so the replay is also run with that much noise added."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab import bakeoff as B  # noqa: E402
from lab.round7_check import boot  # noqa: E402

rng = np.random.default_rng(11)
f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
BASE = ["v_temp", "v_cold", "v_wind", "v_windy", "v_dome", "inj_sum_off", "inj_sum_def",
        "rt_pts_total_120", "rt_pts_total_300", "total_line"]
d = B.question(f, "totals")
# Noisy version: miss 12% of real changes, add false ones at 2.2% of non-changes, per side.
noisy = d.copy()
for s in ("home", "away"):
    v = noisy[f"{s}_qb_new"].to_numpy().copy()
    r = rng.random(len(v))
    v = np.where(v == 1, (r > 0.12).astype(float), (r < 0.022).astype(float))
    noisy[f"{s}_qb_new"] = v
noisy["v_qb_new_any"] = noisy.home_qb_new + noisy.away_qb_new
pb = B.m_logit(BASE, ridge=1000, weekly=True)(d)
out = {}
for name, dd in (("real starter", d), ("pre-game guess (noisy)", noisy)):
    pn = B.m_logit(BASE + ["v_qb_new_any"], ridge=1000, weekly=True)(dd)
    x = d.assign(pb=pb, pn=pn.reindex(d.index))
    x = x[x.pb.notna() & x.pn.notna()]
    x["diff"] = (B.ll(x.y.to_numpy(), x.pb.to_numpy()) - B.ll(x.y.to_numpy(), x.pn.to_numpy())) * 100
    out[name] = {}
    for w, s in (("2014-22", B.DEV), ("2023 on", B.HOLD), ("2014 on", B.TEST)):
        z = x[x.season.isin(s)]
        r = boot(z["diff"], z.K)
        r["seasons_up"] = int((z.groupby("season")["diff"].mean() > 0).sum()); r["seasons"] = int(z.season.nunique())
        out[name][w] = r
        print(f"{name:24s} {w}: adds {r['mean']:+.3f} (90% {r['lo90']:+.3f}..{r['hi90']:+.3f}) p={r['p_not_better']:.3f} "
              f"seasons {r['seasons_up']}/{r['seasons']} n={r['n']}", flush=True)
# Which way does it push?
from hbpredict.model import Logit
tr = d[d.season < 2023]
m = Logit(BASE + ["v_qb_new_any"], ridge=1000, intercept=True).fit(tr, tr.y.to_numpy())
print("weight on new QBs (standardized):", round(float(m.coef[-1]), 4), " over rate with 0/1/2 new QBs:",
      d.groupby("v_qb_new_any").y.agg(["mean", "size"]).round(3).to_dict())
json.dump(out, open(ROOT / "lab/cache/round9.json", "w"), indent=1)
