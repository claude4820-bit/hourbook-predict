"""Does the totals edge hold up against chance? Bootstrap by week (games in one week share
conditions), binomial tests on the confident picks, and the same against the current brain."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab import bakeoff as B  # noqa: E402

rng = np.random.default_rng(7)
f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
COLS = ["v_temp", "v_cold", "v_wind", "v_windy", "v_dome", "inj_sum_off", "inj_sum_def",
        "rt_pts_total_120", "rt_pts_total_300", "total_line"]
d = B.question(f, "totals")
p = B.m_logit(COLS, ridge=1000, weekly=True)(d)
d = d.assign(p=p)[p.notna()]
d["gain"] = (B.ll(d.y.to_numpy(), np.full(len(d), 0.5)) - B.ll(d.y.to_numpy(), d.p.to_numpy())) * 100


def boot(x: pd.Series, groups: pd.Series, n=20000):
    """Mean and one-sided p (chance the true mean is 0 or less), resampling whole weeks."""
    gs = x.groupby(groups).agg(["sum", "count"])
    s, c = gs["sum"].to_numpy(), gs["count"].to_numpy()
    idx = rng.integers(0, len(gs), size=(n, len(gs)))
    means = s[idx].sum(1) / c[idx].sum(1)
    return {"mean": float(x.mean()), "lo90": float(np.quantile(means, 0.05)), "hi90": float(np.quantile(means, 0.95)),
            "p_not_better": float((means <= 0).mean()), "n": int(len(x)), "weeks": int(len(gs))}


def conf(t, edge=0.03):
    c = t[(t.p - 0.5).abs() >= edge]
    won = int(((c.p > 0.5) == (c.y == 1)).sum())
    return {"n": int(len(c)), "won": won, "rate": won / max(len(c), 1),
            "p_vs_50": float(binomtest(won, len(c), 0.5, alternative="greater").pvalue) if len(c) else None,
            "p_vs_breakeven": float(binomtest(won, len(c), 110 / 210, alternative="greater").pvalue) if len(c) else None}


res = {}
for name, seasons in (("2014-2022", B.DEV), ("2023-now", B.HOLD), ("2014-now", B.TEST)):
    t = d[d.season.isin(seasons)]
    res[name] = {"vs_market": boot(t.gain, t.K), "confident": conf(t),
                 "seasons_up": int((t.groupby("season").gain.mean() > 0).sum()), "seasons": int(t.season.nunique())}
    r = res[name]
    print(f"{name}: gain {r['vs_market']['mean']:+.3f} (90% {r['vs_market']['lo90']:+.3f} to {r['vs_market']['hi90']:+.3f}) "
          f"p={r['vs_market']['p_not_better']:.3f} n={r['vs_market']['n']} seasons up {r['seasons_up']}/{r['seasons']} | "
          f"confident {r['confident']['won']}/{r['confident']['n']} = {r['confident']['rate']:.3f} "
          f"p50={r['confident']['p_vs_50']:.3f} pBE={r['confident']['p_vs_breakeven']:.3f}")

# Against the current brain, on the games both called since 2023.
cur = pd.read_csv(ROOT / "reports/replay.csv.gz")
c = cur[cur.question == "totals"].set_index("game_id")
h = d[d.season.isin(B.HOLD) & d.game_id.isin(c.index)].copy()
h["brain"] = c.loc[h.game_id, "brain"].astype(float).to_numpy()
h["diff"] = (B.ll(h.y.to_numpy(), h.brain.to_numpy()) - B.ll(h.y.to_numpy(), h.p.to_numpy())) * 100
res["vs_current_brain"] = boot(h["diff"], h.K)
cb = conf(h.assign(p=h.brain))
cm = conf(h)
res["confident_same_games"] = {"new": cm, "current": cb}
# Brain's own confident flag (its live rule) for reference.
flag = c.loc[h.game_id, "confident"].astype(str).str.lower().eq("true").to_numpy()
bf = h[flag]
res["current_flagged"] = {"n": int(len(bf)), "won": int(((bf.brain > 0.5) == (bf.y == 1)).sum())}
r = res["vs_current_brain"]
print(f"vs current brain since 2023: {r['mean']:+.3f} (90% {r['lo90']:+.3f} to {r['hi90']:+.3f}) p={r['p_not_better']:.3f} n={r['n']}")
print(f"confident on the same games: new {cm['won']}/{cm['n']} ({cm['rate']:.3f}), current at the same 3% edge {cb['won']}/{cb['n']} ({cb['rate']:.3f}), "
      f"current's own confident flag {res['current_flagged']['won']}/{res['current_flagged']['n']}")
json.dump(res, open(ROOT / "lab/cache/round7.json", "w"), indent=1)
