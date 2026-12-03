"""New totals model against the current setup over 12 seasons: the current brain's rule on its own
experts for 2015-2022 (the Everything model can't be replayed honestly before 2023), and the live
brain itself from 2023."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hbpredict import brain, experts as E  # noqa: E402
from lab import bakeoff as B  # noqa: E402
from lab.round7_check import boot, d  # new model's weekly replay, as checked  # noqa: E402

table = pd.read_pickle(ROOT / "lab/cache/replay_long.pkl")
t = table[(table.question == "totals") & table.y.notna()].sort_values("key").reset_index(drop=True)
names = [e.name for e in E.EXPERTS if e.source == "history" and e.name != "all_in"]
P = t[[f"x_{n}" for n in names]].to_numpy(float)
spoke = np.isfinite(P)
Pc = np.clip(np.where(spoke, P, 0.5), 1e-4, 1 - 1e-4)
m = t.m.to_numpy(float)
D = np.where(spoke, np.log(Pc / (1 - Pc)) - m[:, None], 0.0)
y, K = t.y.to_numpy(float), t.key.to_numpy()
p = np.full(len(t), np.nan)
for k in sorted(set(K[(K >= 201500) & (K < 202300)])):
    tr, te = K < k, K == k
    w = brain.fit_weights(D[tr], spoke[tr], y[tr], m[tr], np.ones(len(names), bool))
    p[te] = B.sig(m[te] + D[te] @ w)
old = pd.Series(p, index=t.game_id).dropna()
cur = pd.read_csv(ROOT / "reports/replay.csv.gz")
live = cur[(cur.question == "totals")].set_index("game_id").brain.astype(float).dropna()
current = pd.concat([old, live[~live.index.isin(old.index)]])
x = d[d.game_id.isin(current.index) & d.season.ge(2015)].copy()
x["cur"] = current.reindex(x.game_id).to_numpy()
x["diff"] = (B.ll(x.y.to_numpy(), x.cur.to_numpy()) - B.ll(x.y.to_numpy(), x.p.to_numpy())) * 100
x["cur_gain"] = (B.ll(x.y.to_numpy(), np.full(len(x), .5)) - B.ll(x.y.to_numpy(), x.cur.to_numpy())) * 100
out = {}
for name, s in (("2015-2022", range(2015, 2023)), ("2023-now", range(2023, 2027)), ("2015-now", range(2015, 2027))):
    z = x[x.season.isin(s)]
    out[name] = {"new_vs_current": boot(z["diff"], z.K), "current_vs_market": boot(z.cur_gain, z.K), "new_vs_market": boot(z.gain, z.K),
                 "seasons_new_better": int((z.groupby("season")["diff"].mean() > 0).sum()), "seasons": int(z.season.nunique())}
    r = out[name]
    print(f"{name}: new vs current {r['new_vs_current']['mean']:+.3f} (90% {r['new_vs_current']['lo90']:+.3f}..{r['new_vs_current']['hi90']:+.3f}) "
          f"p={r['new_vs_current']['p_not_better']:.3f} n={r['new_vs_current']['n']} seasons new better {r['seasons_new_better']}/{r['seasons']} | "
          f"current vs market {r['current_vs_market']['mean']:+.3f} p={r['current_vs_market']['p_not_better']:.2f} | new vs market {r['new_vs_market']['mean']:+.3f} p={r['new_vs_market']['p_not_better']:.3f}")
json.dump(out, open(ROOT / "lab/cache/round7b.json", "w"), indent=1)
