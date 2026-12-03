"""Method bake-off: every method replayed season by season against the closing market.

Honest by construction: each test season's model is fit only on earlier seasons, and every
feature describes the game as it stood before kickoff. Seasons 2014-2022 are the
"development" years (used to choose settings); 2023 on is the "holdout" (judged once,
the same years the live brain is scored on).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hbpredict.model import Logit  # noqa: E402

warnings.filterwarnings("ignore")
TRAIN_FROM = 2008
DEV = list(range(2014, 2023))
HOLD = list(range(2023, 2027))
TEST = DEV + HOLD


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sig(x):
    return 1 / (1 + np.exp(-x))


def question(f: pd.DataFrame, q: str) -> pd.DataFrame:
    p = f[f.played & f.season.ge(TRAIN_FROM)].copy()
    if q == "ml":
        p = p[p.home_win != 0.5]
        p["y"] = p.home_win.astype(float)
        p["m"] = logit(p.market_prob.to_numpy())
    elif q == "spread":
        d = p.margin - p.spread_line
        p = p[d != 0]
        p["y"] = (p.margin - p.spread_line > 0).astype(float)
        p["m"] = 0.0
    else:
        d = p.points - p.total_line
        p = p[d != 0]
        p["y"] = (p.points - p.total_line > 0).astype(float)
        p["m"] = 0.0
    p["K"] = p.season * 100 + p.week
    return p


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# ---------------------------------------------------------------- methods
def m_logit(cols, ridge=30.0, weekly=False):
    """Market log-odds plus a ridge-shrunk nudge from `cols`."""
    def run(d: pd.DataFrame) -> pd.Series:
        out = pd.Series(np.nan, index=d.index)
        steps = sorted(d.K[d.season.isin(TEST)].unique()) if weekly else TEST
        for s in steps:
            if weekly:
                tr, te = d.K < s, d.K == s
            else:
                tr, te = d.season < s, d.season == s
            if te.sum() == 0:
                continue
            cs = [c for c in cols if d.loc[tr, c].notna().mean() > 0.5]
            if not cs:
                out[te] = sig(d.m[te]); continue
            mdl = Logit(cs, ridge=ridge, intercept=True).fit(d[tr], d.y[tr].to_numpy(), offset=d.m[tr].to_numpy())
            out[te] = mdl.predict(d[te], offset=d.m[te].to_numpy())
        return out
    return run


def m_gbm(cols, residual=False, **kw):
    from sklearn.ensemble import HistGradientBoostingClassifier
    params = dict(max_iter=150, learning_rate=0.04, max_depth=3, min_samples_leaf=80, l2_regularization=2.0)
    params.update(kw)

    def run(d: pd.DataFrame) -> pd.Series:
        out = pd.Series(np.nan, index=d.index)
        X = d[cols].copy()
        X["m"] = d.m
        for s in TEST:
            tr, te = d.season < s, d.season == s
            if te.sum() == 0:
                continue
            mdl = HistGradientBoostingClassifier(random_state=0, **params).fit(X[tr], d.y[tr])
            p = mdl.predict_proba(X[te])[:, 1]
            out[te] = p
        return out
    return run


def m_gbm_nudge(cols, shrink_ridge=30.0, **kw):
    """Trees learn the market's misses (cross-fitted on past seasons), then a one-weight
    logistic decides how much of that to add to the market."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    params = dict(max_iter=150, learning_rate=0.04, max_depth=3, min_samples_leaf=80, l2_regularization=2.0)
    params.update(kw)

    def run(d: pd.DataFrame) -> pd.Series:
        out = pd.Series(np.nan, index=d.index)
        X = d[cols]
        resid = d.y - sig(d.m)
        for s in TEST:
            tr, te = d.season < s, d.season == s
            if te.sum() == 0:
                continue
            # Out-of-fold tree output for each past season, so the blend weight is fair.
            oof = pd.Series(np.nan, index=d.index)
            past = sorted(d.season[tr].unique())
            for ps in past[-6:]:
                a, b = tr & (d.season != ps), d.season == ps
                oof[b] = HistGradientBoostingRegressor(random_state=0, **params).fit(X[a], resid[a]).predict(X[b])
            full = HistGradientBoostingRegressor(random_state=0, **params).fit(X[tr], resid[tr])
            z = pd.DataFrame({"t": oof})
            ok = tr & oof.notna()
            mdl = Logit(["t"], ridge=shrink_ridge, intercept=False).fit(z[ok], d.y[ok].to_numpy(), offset=d.m[ok].to_numpy())
            zt = pd.DataFrame({"t": full.predict(X[te])}, index=d.index[te])
            out[te] = mdl.predict(zt, offset=d.m[te].to_numpy())
        return out
    return run


def m_alone(col, scale_from_train=True):
    """A rating on its own, no market: logistic on the single column."""
    def run(d):
        out = pd.Series(np.nan, index=d.index)
        for s in TEST:
            tr, te = d.season < s, d.season == s
            mdl = Logit([col], ridge=1.0, intercept=True).fit(d[tr], d.y[tr].to_numpy())
            out[te] = mdl.predict(d[te])
        return out
    return run


# ---------------------------------------------------------------- scoring
def score(d: pd.DataFrame, p: pd.Series, seasons) -> dict:
    t = d[d.season.isin(seasons) & p.notna()]
    pp = p[t.index].to_numpy()
    y, mk = t.y.to_numpy(), sig(t.m.to_numpy())
    diff = ll(y, mk) - ll(y, pp)                    # > 0: better than the market
    bdiff = (y - mk) ** 2 - (y - pp) ** 2
    by = pd.Series(diff, index=t.index).groupby(t.season).mean() * 100
    return {"n": int(len(t)), "gain": float(diff.mean() * 100), "se": float(diff.std(ddof=1) / np.sqrt(len(t)) * 100),
            "brier_gain": float(bdiff.mean() * 1000), "acc": float(((pp > 0.5) == (y == 1)).mean()),
            "mkt_acc": float(((mk > 0.5) == (y == 1)).mean()),
            "seasons_up": int((by > 0).sum()), "seasons": int(len(by)),
            "by_season": {int(k): round(float(v), 2) for k, v in by.items()}}


def run_all(f: pd.DataFrame, methods: dict, qs=("ml", "spread", "totals"), log=print) -> dict:
    res = {}
    for q in qs:
        d = question(f, q)
        res[q] = {}
        for name, (qq, fn) in methods.items():
            if q not in qq:
                continue
            t0 = time.time()
            p = fn(d)
            res[q][name] = {"dev": score(d, p, DEV), "hold": score(d, p, HOLD), "secs": round(time.time() - t0, 1)}
            r = res[q][name]
            log(f"{q:7s} {name:24s} dev {r['dev']['gain']:+.2f}±{r['dev']['se']:.2f} "
                f"hold {r['hold']['gain']:+.2f}±{r['hold']['se']:.2f} (n {r['hold']['n']}) "
                f"acc {r['hold']['acc']:.3f}/{r['hold']['mkt_acc']:.3f}")
    return res
