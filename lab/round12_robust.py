"""Fourth round: is the over/under default fragile? Replays the live code (totals_model.py) from
2015 under other settings, and what its calls would have earned at the usual -110 price."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hbpredict import data, weather, injuries, variables as V, totals_model as TM  # noqa: E402

g = data.load(ROOT / "data" / "games.csv")
g = weather.attach(g, weather.load_cache(ROOT / "data" / "weather.csv"))
g = injuries.attach(g, injuries.load_cache(ROOT / "data" / "injuries.csv"))
ctx = V.build_context(g)
rng = np.random.default_rng(5)


def weekly_boot(v: np.ndarray, k: np.ndarray, n: int = 5000):
    keys = np.unique(k)
    sums = pd.Series(v).groupby(k).sum().reindex(keys).to_numpy()
    cnt = pd.Series(v).groupby(k).size().reindex(keys).to_numpy()
    idx = rng.integers(0, len(keys), (n, len(keys)))
    m = sums[idx].sum(1) / cnt[idx].sum(1)
    return float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95)), float((m <= 0).mean())


def run(label, ridge=1000.0, train_from=2008, score_from=2015, feats=None):
    keep = (TM.RIDGE, TM.TRAIN_FROM, TM.SCORE_FROM, TM.FEATURES)
    TM.RIDGE, TM.TRAIN_FROM, TM.SCORE_FROM = ridge, train_from, score_from
    if feats is not None:
        TM.FEATURES = feats
    try:
        x = TM.frame(ctx)
        r = TM.replay(ctx, x)
    finally:
        TM.RIDGE, TM.TRAIN_FROM, TM.SCORE_FROM, TM.FEATURES = keep
    y, p = r.y.to_numpy(float), np.clip(r.p.to_numpy(float), 1e-6, 1 - 1e-6)
    gain = (np.log(2) + y * np.log(p) + (1 - y) * np.log(1 - p)) * 100
    k = (r.season * 100 + r.week).to_numpy()
    lo, hi, pv = weekly_boot(gain, k)
    old, new = r.season < 2023, r.season >= 2023
    print(f"{label:34s} n={len(r)} gain {gain.mean():+.3f} (90% {lo:+.3f}..{hi:+.3f}, p {pv:.3f}) "
          f"2015-22 {gain[old].mean():+.3f} 2023 on {gain[new].mean():+.3f} "
          f"seasons up {(pd.Series(gain).groupby(r.season.to_numpy()).mean() > 0).sum()}/{r.season.nunique()}", flush=True)
    return r


base = run("as shipped (ridge 1000, from 2008)")
for rd in (300.0, 3000.0):
    run(f"ridge {rd:g}", ridge=rd)
run("train from 2012", train_from=2012)
F = TM.FEATURES
run("without weather", feats=[c for c in F if c not in TM.GROUPS["weather"]])
run("without injuries", feats=[c for c in F if c not in TM.GROUPS["injuries"]])
run("without scoring ratings", feats=[c for c in F if c not in ("pts_total_120", "pts_total_300")])

# What the calls would have earned at -110 (pushes are already out).
r = base
hit = ((r.p >= 0.5) == (r.y == 1)).to_numpy()
k = (r.season * 100 + r.week).to_numpy()
win = 100 / 110
print("\nAt -110 (break-even 52.4%), 2015 on:")
for edge in (0.0, 0.02, 0.03, 0.04, 0.05):
    m = (np.abs(r.p - 0.5) >= edge).to_numpy() if edge else np.ones(len(r), bool)
    pnl = np.where(hit[m], win, -1.0)
    lo, hi, pv = weekly_boot(pnl, k[m])
    per = pd.Series(pnl).groupby(r.season.to_numpy()[m]).mean()
    print(f"  calls {edge:.0%}+ from 50%: {int(m.sum())} bets, won {hit[m].mean():.1%}, return per bet {pnl.mean():+.1%} "
          f"(90% {lo:+.1%}..{hi:+.1%}, p {pv:.3f}), seasons up {(per > 0).sum()}/{len(per)}")
    if edge == 0.03:
        print("   by season:", {int(s): f"{v:+.0%}" for s, v in per.items()})
