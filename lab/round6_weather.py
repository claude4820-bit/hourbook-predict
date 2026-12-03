"""Is the totals edge from weather honest? The backtest's later seasons use observed weather over
the whole game (archive), which the market couldn't know. Re-score using only what's known at
kickoff: the gamebook's kickoff temperature and wind (no rain)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab import bakeoff as B  # noqa: E402

f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
g = f.copy()
t = pd.to_numeric(g.temp, errors="coerce"); w = pd.to_numeric(g.wind, errors="coerce")
g["k_temp"] = np.where(g.indoor, 70.0, t)
g["k_wind"] = np.where(g.indoor, 0.0, w)
g["k_cold"] = ((g.k_temp <= 32) & ~g.indoor).astype(float).where(g.k_temp.notna())
g["k_windy"] = (g.k_wind >= 15).astype(float).where(g.k_wind.notna())
TI = ["inj_sum_off", "inj_sum_def"]; TP = ["rt_pts_total_120", "rt_pts_total_300", "total_line"]
V = {"observed over the game (as built)": ["v_temp", "v_cold", "v_wind", "v_windy", "v_rain", "v_dome"],
     "observed, no rain": ["v_temp", "v_cold", "v_wind", "v_windy", "v_dome"],
     "kickoff gamebook only": ["k_temp", "k_cold", "k_wind", "k_windy", "v_dome"],
     "kickoff gamebook wind only": ["k_wind", "k_windy", "v_dome"],
     "no weather": []}
d = B.question(g, "totals")
# Only games where the gamebook has kickoff wind, so every variant is judged on the same games.
d = d[d.k_wind.notna()]
for name, wc in V.items():
    p = B.m_logit(wc + TI + TP, ridge=1000)(d)
    a, b = B.score(d, p, B.DEV), B.score(d, p, B.HOLD)
    print(f"{name:36s} dev {a['gain']:+.3f}±{a['se']:.3f} ({a['seasons_up']}/{a['seasons']}) n{a['n']}  hold {b['gain']:+.3f}±{b['se']:.3f} ({b['seasons_up']}/{b['seasons']}) n{b['n']}", flush=True)
# Direction: how wind moves the over chance in the fitted model (sanity check).
dd = d[d.season < 2023]
from hbpredict.model import Logit
m = Logit(["k_wind", "k_temp", "v_dome"] + TI + TP, ridge=1000, intercept=True).fit(dd, dd.y.to_numpy(), offset=dd.m.to_numpy())
print({k: round(float(v), 4) for k, v in zip(m.names if hasattr(m, 'names') else [], getattr(m, 'coef_', getattr(m, 'w', [])))})
