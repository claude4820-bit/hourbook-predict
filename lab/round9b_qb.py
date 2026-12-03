"""Round 9 again with round 5's two QB variables (new starters in the game, and away minus home),
weekly refits, real starter vs the pre-game guess with its error rate."""
import sys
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
noisy = d.copy()
for s in ("home", "away"):
    v = noisy[f"{s}_qb_new"].to_numpy().copy()
    r = rng.random(len(v))
    noisy[f"{s}_qb_new"] = np.where(v == 1, (r > 0.12).astype(float), (r < 0.022).astype(float))
noisy["v_qb_new_any"] = noisy.home_qb_new + noisy.away_qb_new
noisy["v_qb_change"] = noisy.away_qb_new - noisy.home_qb_new
for weekly in (False, True):
    pb = B.m_logit(BASE, ridge=1000, weekly=weekly)(d)
    for name, dd in (("real", d), ("guess", noisy)):
        pn = B.m_logit(BASE + ["v_qb_change", "v_qb_new_any"], ridge=1000, weekly=weekly)(dd)
        x = d.assign(pb=pb, pn=pn.reindex(d.index))
        x = x[x.pb.notna() & x.pn.notna()]
        x["diff"] = (B.ll(x.y.to_numpy(), x.pb.to_numpy()) - B.ll(x.y.to_numpy(), x.pn.to_numpy())) * 100
        for w, s in (("2014-22", B.DEV), ("2023 on", B.HOLD), ("2014 on", B.TEST)):
            z = x[x.season.isin(s)]
            r = boot(z["diff"], z.K)
            up = int((z.groupby("season")["diff"].mean() > 0).sum())
            print(f"weekly={weekly} {name:5s} {w}: {r['mean']:+.3f} (90% {r['lo90']:+.3f}..{r['hi90']:+.3f}) "
                  f"p={r['p_not_better']:.3f} seasons {up}/{z.season.nunique()}", flush=True)
