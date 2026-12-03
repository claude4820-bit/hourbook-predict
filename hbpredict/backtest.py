"""The backtest, in two honest steps.

1. Pick variables (2015-2022). For each bet type, start from its BASE and add
   the variable that improves the out-of-season log loss most, one at a time,
   until nothing helps by a meaningful amount. Each season is predicted by a
   model trained only on the seasons before it.

2. Test (2023 week 1 to the latest finished week). With the variables fixed
   from step 1, refit every week on everything played before that week and
   predict the week's games. Nothing from 2023 on was used to choose anything,
   so these are the numbers to trust.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import variables as V
from .bets import ALL, parlay
from .model import Logit, bands, log_loss, scores

TRAIN_FROM = 2010
SCREEN_SEASONS = list(range(2015, 2023))
TEST_FROM = 2023
MIN_GAIN = 0.0003   # average log loss per game a variable must save to be kept
MAX_ADD = 12

BREAKEVEN_110 = 110 / 210   # 52.4% to break even at -110
BREAKEVEN_HOURBOOK = 140 / 240  # 58.3% at Hourbook's -140 spreads and totals


def frames(ctx: pd.DataFrame, bet):
    """X (variables), y (outcome), ok (scored rows), meta (season, week, kickoff, ids)."""
    if bet.KIND == "game":
        X = V.game_matrix(ctx, bet.USES)
        y, ok = bet.target(ctx)
        meta = ctx[["season", "week", "kickoff", "game_id", "espn", "home", "away"]].copy()
        meta["side"] = ""
        meta["market"] = ctx.market_prob
    else:
        rows = V.side_matrix(ctx, bet.USES)
        y, ok = bet.target_sides(ctx, rows)
        X = rows[bet.USES]
        meta = ctx.loc[rows.game_row, ["season", "week", "kickoff", "game_id", "espn", "home", "away"]].reset_index(drop=True)
        meta["side"] = rows.side.to_numpy()
        meta["market"] = np.nan
    meta["key"] = meta.season * 100 + meta.week
    return X, y.astype(float), ok.fillna(False).astype(bool), meta


def _season_ll(X, y, ok, meta, names):
    """Out-of-season log loss over the screening seasons, plus per-season values."""
    per = {}
    tot, n = 0.0, 0
    for s in SCREEN_SEASONS:
        tr = ok & meta.season.between(TRAIN_FROM, s - 1)
        te = ok & meta.season.eq(s)
        if te.sum() == 0 or tr.sum() < 200:
            continue
        m = Logit(names).fit(X[tr], y[tr].to_numpy())
        ll = log_loss(y[te], m.predict(X[te]))
        per[s] = ll
        tot += ll * te.sum()
        n += te.sum()
    return tot / n, per


def screen(bet, X, y, ok, meta, log=print):
    base = list(bet.BASE)
    base_ll, base_per = _season_ll(X, y, ok, meta, base)
    single = []
    for v in bet.USES:
        if v in base:
            continue
        ll, per = _season_ll(X, y, ok, meta, base + [v])
        helped = sum(per[s] < base_per[s] for s in per)
        single.append({"variable": v, "label": V.label(v), "gain": base_ll - ll, "seasons_helped": helped, "seasons": len(per)})
    chosen = list(base)
    cur_ll, cur_per = base_ll, base_per
    steps = []
    for _ in range(MAX_ADD):
        best = None
        for v in bet.USES:
            if v in chosen:
                continue
            ll, per = _season_ll(X, y, ok, meta, chosen + [v])
            if best is None or ll < best[1]:
                best = (v, ll, per)
        if not best or cur_ll - best[1] < MIN_GAIN:
            break
        helped = sum(best[2][s] < cur_per[s] for s in best[2])
        steps.append({"variable": best[0], "label": V.label(best[0]), "gain": cur_ll - best[1], "seasons_helped": helped})
        chosen.append(best[0])
        cur_ll, cur_per = best[1], best[2]
    # Direction of each kept variable, from a fit on all screening data.
    tr = ok & meta.season.between(TRAIN_FROM, SCREEN_SEASONS[-1])
    m = Logit(chosen).fit(X[tr], y[tr].to_numpy())
    signs = {n: float(c) for n, c in zip(chosen, m.coef[1:])}
    kept = set(chosen)
    for r in single:
        r["kept"] = r["variable"] in kept
        r["gain_x1000"] = round(r.pop("gain") * 1000, 2)
    for r in steps:
        r["gain_x1000"] = round(r.pop("gain") * 1000, 2)
        r["weight"] = round(signs.get(r["variable"], 0.0), 3)
    single.sort(key=lambda r: -r["gain_x1000"])
    log(f"{bet.NAME}: kept {chosen} (screen log loss {base_ll:.4f} -> {cur_ll:.4f})")
    return {"base": base, "selected": chosen, "screen_logloss": {"base": round(base_ll, 4), "final": round(cur_ll, 4)},
            "steps": steps, "single": single}


def _models_for(bet, selected):
    market = set(getattr(bet, "MARKET", []))
    if bet.NAME == "moneyline":
        own = [v for v in selected if v not in market]
        if "elo" not in own:
            own = ["elo"] + own
        return {"ai": selected, "ai_without_line": own, "line": ["line"], "elo": ["elo"], "home_field": ["home_field"]}
    return {"ai": selected, "coin": None}


def walk_forward(bet, X, y, ok, meta, selected, log=print) -> pd.DataFrame:
    models = _models_for(bet, selected)
    test_keys = sorted(meta.key[ok & meta.season.ge(TEST_FROM)].unique())
    out = []
    for k in test_keys:
        te = ok & meta.key.eq(k)
        start = meta.kickoff[te].min()
        tr = ok & meta.season.ge(TRAIN_FROM) & (meta.kickoff < start)
        rows = meta[te][["season", "week", "game_id", "espn", "side", "market"]].copy()
        rows["y"] = y[te].to_numpy()
        for name, names in models.items():
            if names is None:
                p = np.full(te.sum(), 0.5)
            else:
                p = Logit(names).fit(X[tr], y[tr].to_numpy()).predict(X[te])
            out.append(rows.assign(model=name, p=p))
        if bet.NAME == "moneyline":
            out.append(rows.assign(model="line_raw", p=rows.market.to_numpy()))
    res = pd.concat(out, ignore_index=True)
    res["bet"] = bet.NAME
    log(f"{bet.NAME}: walked forward through {len(test_keys)} weeks")
    return res


def _pick_record(d: pd.DataFrame, min_conf: float = 0.0) -> dict:
    conf = np.maximum(d.p, 1 - d.p)
    d = d[conf >= min_conf]
    hit = ((d.p > 0.5) == (d.y > 0.5))
    w = int(hit.sum())
    return {"n": int(len(d)), "won": w, "lost": int(len(d) - w), "hit": round(float(hit.mean()), 4) if len(d) else None}


def summarize(results: dict[str, pd.DataFrame], screens: dict) -> dict:
    out = {"bets": {}}
    for bet in ALL:
        r = results[bet.NAME]
        b = {"label": bet.LABEL, "selected": screens[bet.NAME]["selected"],
             "selected_labels": [V.label(v) for v in screens[bet.NAME]["selected"]], "models": {}}
        for m, d in r.groupby("model"):
            b["models"][m] = scores(d.y, d.p)
            b["models"][m]["by_season"] = {int(s): scores(x.y, x.p) for s, x in d.groupby("season")}
        ai = r[r.model == "ai"]
        b["ai_bands"] = bands(ai.y, ai.p)
        b["ai_picks"] = _pick_record(ai)
        b["ai_picks_55"] = _pick_record(ai, 0.55)
        b["ai_picks_60"] = _pick_record(ai, 0.60)
        out["bets"][bet.NAME] = b
    # Is the moneyline model really better than the line? Resample whole weeks.
    ml = results["moneyline"]
    a = ml[ml.model == "ai"].set_index(["season", "week", "game_id"]).sort_index()
    l = ml[ml.model == "line_raw"].set_index(["season", "week", "game_id"]).sort_index()
    eps = 1e-6
    def ll(p, y):
        p = np.clip(p, eps, 1 - eps)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    diff = (ll(l.p.to_numpy(), l.y.to_numpy()) - ll(a.p.to_numpy(), a.y.to_numpy()))
    wk = pd.Series(diff, index=a.index).groupby(level=[0, 1]).agg(["sum", "count"])
    rng = np.random.default_rng(7)
    boots = []
    for _ in range(2000):
        s = wk.iloc[rng.integers(0, len(wk), len(wk))]
        boots.append(s["sum"].sum() / s["count"].sum())
    lo, hi = np.percentile(boots, [5, 95])
    out["ai_vs_line"] = {"logloss_saved_per_game": round(float(diff.mean()), 4),
                         "range_90": [round(float(lo), 4), round(float(hi), 4)],
                         "share_of_resamples_better": round(float(np.mean(np.array(boots) > 0)), 3)}
    # Parlays from the moneyline model.
    ml = results["moneyline"]
    ai = ml[ml.model == "ai"][["season", "week", "game_id", "p", "y", "market"]].rename(columns={"market": "m"})
    for legs in (2, 3):
        rows = [parlay.weekly(w, legs) for _, w in ai.groupby(["season", "week"])]
        rows = [x for x in rows if x]
        out[f"parlay_{legs}"] = {
            "weeks": len(rows), "hit": sum(x["hit"] for x in rows),
            "expected_model": round(sum(x["model"] for x in rows), 1),
            "expected_market": round(sum(x["market"] for x in rows), 1),
        }
    out["breakeven"] = {"at_-110": round(BREAKEVEN_110, 4), "hourbook_-140": round(BREAKEVEN_HOURBOOK, 4)}
    return out


def run(ctx: pd.DataFrame, log=print) -> tuple[dict, dict[str, pd.DataFrame]]:
    screens, results = {}, {}
    for bet in ALL:
        X, y, ok, meta = frames(ctx, bet)
        screens[bet.NAME] = screen(bet, X, y, ok, meta, log)
        results[bet.NAME] = walk_forward(bet, X, y, ok, meta, screens[bet.NAME]["selected"], log)
    summary = summarize(results, screens)
    played = ctx[ctx.played]
    summary["meta"] = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "variables_version": V.VERSION,
        "data_through": str(played.gameday.max()),
        "train_from": TRAIN_FROM, "screen_seasons": [SCREEN_SEASONS[0], SCREEN_SEASONS[-1]],
        "test_from": TEST_FROM,
        "test_through": f"{int(played.season.max())} week {int(played[played.season == played.season.max()].week.max())}",
        "variables_total": len(V.REGISTRY),
    }
    summary["screens"] = screens
    return summary, results
