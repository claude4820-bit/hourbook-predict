"""Fifth round: does this week's line overreact? Team ratings built from earlier games' closing
lines (what the market itself said about each offense and defense, recent games counting more)
give the line you'd expect this week. The gap between this week's line and that one is tested
one question at a time against the current setup."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hbpredict import data, ratings as R, variables as V, weather  # noqa: E402
from lab import bakeoff as B  # noqa: E402
from lab.round7_check import boot  # noqa: E402

g = data.load(ROOT / "data" / "games.csv")
g = weather.attach(g, weather.load_cache(ROOT / "data" / "weather.csv"))
ctx = V.build_context(g)


def implied_expect(ctx, tau, from_season=2008, lam=R.LAM):
    teams = sorted(set(ctx.home) | set(ctx.away))
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    p = ctx[ctx.played & ctx.spread_line.notna() & ctx.total_line.notna()]
    rows = []
    for s, o, sign in (("home", "away", 1), ("away", "home", -1)):
        rows.append(pd.DataFrame({"team": p[s], "opp": p[o], "kickoff": p.kickoff,
                                  "home": np.where(p.neutral, 0, sign), "pts": p[f"implied_{s}"]}))
    obs = pd.concat(rows, ignore_index=True).sort_values("kickoff")
    eh = pd.Series(np.nan, index=ctx.index); ea = eh.copy()
    for _, wk in ctx[ctx.season >= from_season].groupby(["season", "week"]):
        start = wk.kickoff.min()
        prior = obs[obs.kickoff < start]
        if len(prior) < R.MIN_GAMES:
            continue
        age = (start - prior.kickoff).dt.total_seconds().to_numpy() / 86400
        w = np.exp(-age / tau)
        keep = w > 1e-3
        b = R._solve(prior[keep].assign(w=w[keep]), ix, lam)
        hi, ai = wk.home.map(ix).to_numpy(), wk.away.map(ix).to_numpy()
        h = b[-1] * (~wk.neutral).to_numpy()
        eh[wk.index] = b[-2] + b[hi] + b[n + ai] + h
        ea[wk.index] = b[-2] + b[ai] + b[n + hi]
    return eh, ea


feats = pd.DataFrame({"game_id": ctx.game_id})
for tau in (60, 180):
    eh, ea = implied_expect(ctx, tau)
    feats[f"mk_total_gap_{tau}"] = ctx.total_line - (eh + ea)
    feats[f"mk_spread_gap_{tau}"] = ctx.spread_line - (eh - ea)
f = pd.read_pickle(ROOT / "lab/cache/frame.pkl").merge(feats, on="game_id", how="left")
f.index = range(len(f))
print(feats.describe().round(2).to_string())
TOT = ["v_temp", "v_cold", "v_wind", "v_windy", "v_dome", "inj_sum_off", "inj_sum_def",
       "rt_pts_total_120", "rt_pts_total_300", "total_line"]
ML = ["v_form_margin3", "v_form_margin8", "v_form_win5", "v_season_margin", "v_offense5", "v_defense5",
      "v_streak", "rt_mov_120", "rt_mov_300", "spread_line"]
PLAN = {"totals": (TOT, 1000, ["mk_total_gap_60", "mk_total_gap_180"]),
        "spread": ([], 1000, ["mk_spread_gap_60", "mk_spread_gap_180"]),
        "ml": (ML, 300, ["mk_spread_gap_60", "mk_spread_gap_180"])}
for q, (base, ridge, add) in PLAN.items():
    d = B.question(f, q)
    pb = B.m_logit(base, ridge=ridge, weekly=True)(d) if base else pd.Series(B.sig(d.m.to_numpy()), index=d.index)
    pn = B.m_logit(base + add, ridge=ridge, weekly=True)(d)
    x = d.assign(pb=pb, pn=pn)
    x = x[x.pb.notna() & x.pn.notna()]
    x["diff"] = (B.ll(x.y.to_numpy(), x.pb.to_numpy()) - B.ll(x.y.to_numpy(), x.pn.to_numpy())) * 100
    for w, s in (("2014-22", B.DEV), ("2023 on", B.HOLD)):
        z = x[x.season.isin(s)]
        r = boot(z["diff"], z.K)
        up = int((z.groupby("season")["diff"].mean() > 0).sum())
        print(f"{q:7s} line vs line-implied ratings {w}: {r['mean']:+.3f} (90% {r['lo90']:+.3f}..{r['hi90']:+.3f}) "
              f"p={r['p_not_better']:.3f} seasons {up}/{z.season.nunique()} n={r['n']}", flush=True)
    # Which way: over rate (or home cover rate) by gap fifth.
    col = add[0]
    z = x[x[col].notna()]
    print("   y rate by gap fifth:", z.groupby(pd.qcut(z[col], 5, duplicates="drop"), observed=True).y.mean().round(3).tolist())
