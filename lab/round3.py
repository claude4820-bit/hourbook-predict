"""Round 3: experts plus a brain, over 12 seasons instead of 4.

1. Replay the study's own experts week by week from 2013 (its usual code, earlier start).
2. Add new experts the same way (weekly, market-anchored): ratings, play-by-play, injuries.
3. Try different ways to weigh experts, each walked forward week by week from 2015.
The 'Everything model' expert is left out before 2023: its variables were picked by looking
at 2015-2022, so it would be peeking there.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hbpredict import brain, experts as E  # noqa: E402
from hbpredict.model import Logit  # noqa: E402
from lab import bakeoff as B  # noqa: E402

brain.TRAIN_FROM, brain.WARMUP_FROM, brain.SCORE_FROM = 2008, 2013, 2015
f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
selected = json.load(open(ROOT / "model/selected.json"))["selected"]
cache = ROOT / "lab/cache/replay_long.pkl"
t0 = time.time()
if cache.exists():
    table = pd.read_pickle(cache)
else:
    table = brain.replay(f, selected, None, log=lambda s: print(s, flush=True))
    table.to_pickle(cache)
print(f"own experts replayed in {time.time()-t0:.0f}s", flush=True)

NEW = {
    "moneyline": {"mov_ratings": ["rt_mov_120", "rt_mov_300", "spread_line"],
                  "pts_ratings": ["rt_pts_margin_120", "rt_pts_margin_300", "spread_line"],
                  "epa_ratings": ["rt_epa_120", "rt_epa_300", "rt_succ_120", "spread_line"],
                  "epa_recent": ["epa_net_h8", "succ_net_h8", "epa_pass_net_h8", "epa_rush_net_h8", "spread_line"],
                  "injuries": ["inj_qb", "inj_off", "inj_def"]},
    "totals": {"t_pts_ratings": ["rt_pts_total_120", "rt_pts_total_300", "total_line"],
               "t_epa": ["epa_sum_h8", "succ_sum_h8", "plays_sum_h8", "pass_rate_sum_h8", "rt_epa_sum_120", "total_line"],
               "t_injuries": ["inj_sum_off", "inj_sum_def"]},
}
NEW["spread"] = dict(NEW["moneyline"])
QMAP = {"moneyline": "ml", "spread": "spread", "totals": "totals"}
cache2 = ROOT / "lab/cache/replay_new.pkl"
if cache2.exists():
    table = pd.read_pickle(cache2)
else:
    for q, ex in NEW.items():
        d = B.question(f, QMAP[q])
        d = d[d.season >= 2008]
        rows = table.question == q
        gid_row = pd.Series(table.index[rows], index=table.game_id[rows])
        for name, cols in ex.items():
            col = f"x_{name}"
            if col not in table:
                table[col] = np.nan
            for k in sorted(d.K[d.season >= 2013].unique()):
                tr, te = d.K < k, d.K == k
                cs = [c for c in cols if d.loc[tr, c].notna().mean() > 0.5]
                if not cs or tr.sum() < 200:
                    continue
                mdl = Logit(cs, ridge=brain.EXPERT_RIDGE, intercept=False).fit(d[tr], d.y[tr].to_numpy(), offset=d.m[tr].to_numpy())
                p = mdl.predict(d[te], offset=d.m[te].to_numpy())
                idx = gid_row.reindex(d.game_id[te]).to_numpy()
                ok = ~pd.isna(idx)
                table.loc[idx[ok].astype(int), col] = p[ok]
            print(f"new expert {q} {name} {time.time()-t0:.0f}s", flush=True)
    table.to_pickle(cache2)

OWN = [e.name for e in E.EXPERTS if e.source == "history"]


def matrix(t, names):
    P = t[[f"x_{n}" for n in names]].to_numpy(float)
    spoke = np.isfinite(P)
    Pc = np.clip(np.where(spoke, P, 0.5), 1e-4, 1 - 1e-4)
    D = np.where(spoke, np.log(Pc / (1 - Pc)) - t.m.to_numpy(float)[:, None], 0.0)
    return D, spoke


def rule_brain(prior=1000, gate=True):
    def fit(D, spoke, y, m):
        old = brain.PRIOR_GAMES
        brain.PRIOR_GAMES = prior
        if gate:
            w = brain.fit_weights(D, spoke, y, m, np.ones(D.shape[1], bool))
        else:
            og = brain.own_gain
            brain.own_gain = lambda *a: 1.0
            w = brain.fit_weights(D, spoke, y, m, np.ones(D.shape[1], bool))
            brain.own_gain = og
        brain.PRIOR_GAMES = old
        return w
    return fit


def rule_equal(shrink=0.5):
    def fit(D, spoke, y, m):
        return np.full(D.shape[1], shrink / max(1, D.shape[1]))
    return fit


def rule_equal_gated(shrink=1.0):
    def fit(D, spoke, y, m):
        g = np.array([brain.own_gain(D, spoke, y, m, j) if spoke[:, j].sum() >= 20 else -1 for j in range(D.shape[1])])
        k = (g > 0).sum()
        return np.where(g > 0, shrink / max(1, k), 0.0)
    return fit


def rule_hedge(eta=0.02, recent=None):
    def fit(D, spoke, y, m):
        rows = slice(-recent, None) if recent else slice(None)
        Dr, sr, yr, mr = D[rows], spoke[rows], y[rows], m[rows]
        gains = np.array([np.sum(B.ll(yr[sr[:, j]], B.sig(mr[sr[:, j]])) - B.ll(yr[sr[:, j]], B.sig(mr[sr[:, j]] + Dr[sr[:, j], j])))
                          for j in range(D.shape[1])])
        z = np.concatenate([[0.0], eta * gains])  # index 0 = the market itself
        w = np.exp(z - z.max())
        w /= w.sum()
        return w[1:]
    return fit


def rule_best_single():
    def fit(D, spoke, y, m):
        g = np.array([brain.own_gain(D, spoke, y, m, j) if spoke[:, j].sum() >= 50 else -1 for j in range(D.shape[1])])
        w = np.zeros(D.shape[1])
        if g.max() > 0:
            w[int(np.argmax(g))] = 1.0
        return w
    return fit


def rule_free(ridge_mult=1000):
    def fit(D, spoke, y, m):
        k = D.shape[1]
        lam = np.array([0.25 * ridge_mult * max(1e-6, float(np.mean(D[spoke[:, j], j] ** 2))) if spoke[:, j].any() else 1e6 for j in range(k)])
        b = np.zeros(k)
        for _ in range(60):
            p = B.sig(m + D @ b)
            g = D.T @ (p - y) + lam * b
            H = (D * (p * (1 - p))[:, None]).T @ D + np.diag(lam)
            step = np.linalg.solve(H, g)
            b -= step
            if np.abs(step).max() < 1e-8:
                break
        return b
    return fit


def walk(t, names, rule, start=2015):
    t = t[t.y.notna()].sort_values("key").reset_index(drop=True)
    D, spoke = matrix(t, names)
    y, m, K = t.y.to_numpy(float), t.m.to_numpy(float), t.key.to_numpy()
    p = np.full(len(t), np.nan)
    conf = np.zeros(len(t), bool)
    for k in sorted(set(K[K >= start * 100])):
        tr, te = K < k, K == k
        w = rule(D[tr], spoke[tr], y[tr], m[tr])
        p[te] = B.sig(m[te] + D[te] @ w)
        pp, c, _, _ = brain.combine(m[te], D[te], spoke[te], np.maximum(w, 0), "", names)
        conf[te] = c
    return t, p, conf


def summary(t, p, seasons):
    s = t.season.isin(seasons).to_numpy() & np.isfinite(p)
    y, mk, pp = t.y.to_numpy()[s], B.sig(t.m.to_numpy()[s]), p[s]
    d = B.ll(y, mk) - B.ll(y, pp)
    by = pd.Series(d, index=t.season[s]).groupby(level=0).mean()
    return {"n": int(s.sum()), "gain": float(d.mean() * 100), "se": float(d.std(ddof=1) / np.sqrt(s.sum()) * 100),
            "acc": float(((pp > .5) == (y == 1)).mean()), "mkt_acc": float(((mk > .5) == (y == 1)).mean()),
            "seasons_up": int((by > 0).sum()), "seasons": int(len(by))}


DEV, HOLD = list(range(2015, 2023)), list(range(2023, 2027))
NOALL = [n for n in OWN if n != "all_in"]
res = {}
for q in E.QUESTIONS:
    t = table[table.question == q]
    newn = list(NEW[q].keys())
    sets = {"own": NOALL, "own+new": NOALL + newn, "new_only": newn}
    rules = {"brain (current rule)": rule_brain(), "brain, no gate": rule_brain(gate=False),
             "brain, prior 300": rule_brain(300), "brain, prior 3000": rule_brain(3000),
             "equal split": rule_equal(0.5), "equal split, gated": rule_equal_gated(1.0),
             "hedge": rule_hedge(0.02), "hedge, last 2 seasons": rule_hedge(0.02, 550),
             "best single expert": rule_best_single(), "free stacking": rule_free()}
    res[q] = {}
    for sname, names in sets.items():
        for rname, rule in rules.items():
            if sname != "own+new" and rname not in ("brain (current rule)", "equal split, gated", "hedge"):
                continue
            tt, p, conf = walk(t, names, rule)
            r = {"dev": summary(tt, p, DEV), "hold": summary(tt, p, HOLD),
                 "conf_hold_n": int((conf & tt.season.isin(HOLD).to_numpy()).sum()),
                 "conf_hold_won": int((conf & tt.season.isin(HOLD).to_numpy() & ((p > .5) == (tt.y.to_numpy() == 1))).sum())}
            res[q][f"{sname} | {rname}"] = r
            print(f"{q:9s} {sname:8s} {rname:22s} dev {r['dev']['gain']:+.2f}±{r['dev']['se']:.2f} ({r['dev']['seasons_up']}/{r['dev']['seasons']}) "
                  f"hold {r['hold']['gain']:+.2f}±{r['hold']['se']:.2f} ({r['hold']['seasons_up']}/{r['hold']['seasons']}) "
                  f"conf {r['conf_hold_won']}/{r['conf_hold_n']}", flush=True)
json.dump(res, open(ROOT / "lab/cache/round3.json", "w"), indent=1)
print(f"done {time.time()-t0:.0f}s")
