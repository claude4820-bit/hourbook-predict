"""The brain: listens to every expert and trusts the ones that keep beating the market.

How it decides, for each question (who wins, spread, total):

1. Start from the market: the betting line's chance (for spreads and totals
   the line makes it a coin flip, 50%).
2. Each expert says how far its idea moves that chance (its "nudge").
3. The brain adds up the nudges, each times the expert's trust (its weight).
   Weights are learned from how well each expert's past calls did against
   the market, measured by log loss (how good the chances were, not just
   whether the pick won). Weights start at zero and can't go below it, and
   only experts whose own calls have beaten the market get any trust at all.
4. Shrinkage: an expert needs about PRIOR_GAMES games of evidence before it
   gets even half the trust its record would suggest, so a lucky week can't
   swing things. (300 and 1000 were both tried on the replay; 1000 is steadier
   and slightly better, so it's the setting.)
5. A pick is flagged "confident" only when the brain is at least EDGE away
   from the market and at least two trusted experts agree with no trusted
   expert pushing the other way. Everything else is "low".

The replay rebuilds all of this week by week from 2021 (experts) and 2023
(brain), using only games played before each week, so the scoreboard shows
what the brain would really have done.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import experts as E
from . import variables as V
from .bets import moneyline, spread, totals
from .model import Logit

TRAIN_FROM = 2010
WARMUP_FROM = 2021      # experts start making replay calls here
SCORE_FROM = 2023       # the brain is scored from here (Ram's "from January 2024" window is inside it)
EXPERT_RIDGE = 10.0
PRIOR_GAMES = 1000
MAX_W = 1.5
MIN_ROWS = 20
TRUSTED = 0.15
EDGE = 0.03
OPPOSE = 0.05
BETS = {"moneyline": moneyline, "spread": spread, "totals": totals}
LN2 = float(np.log(2))


def sig(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def keys(ctx: pd.DataFrame) -> pd.Series:
    return ctx.season * 100 + ctx.week


def market_logit(ctx: pd.DataFrame, q: str) -> pd.Series:
    if q == "moneyline":
        return pd.Series(V.logit(ctx.market_prob.to_numpy(float)), index=ctx.index)
    line = ctx.spread_line if q == "spread" else ctx.total_line
    return pd.Series(0.0, index=ctx.index).where(line.notna())


def question_frame(ctx: pd.DataFrame, q: str, selected: dict):
    names = sorted({v for e in E.EXPERTS if e.source == "history" and q in e.questions
                    for v in E.variables_for(e, q, selected)})
    X = V.game_matrix(ctx, names)
    y, ok = BETS[q].target(ctx)
    m = market_logit(ctx, q)
    ok = ok.fillna(False).astype(bool) & m.notna()
    return X, y.astype(float), ok, m


def fit_expert(e: E.Expert, q: str, X, y, m, mask, selected) -> Logit | None:
    names = E.variables_for(e, q, selected)
    if not names or mask.sum() < 200:
        return None
    return Logit(names, ridge=EXPERT_RIDGE, intercept=False).fit(
        X.loc[mask], y[mask].to_numpy(), offset=m[mask].to_numpy())


# ---------------------------------------------------------------------------
# Replay: every expert's call on every game from WARMUP_FROM, made the week before
# ---------------------------------------------------------------------------

def replay(ctx: pd.DataFrame, selected: dict, markets: pd.DataFrame | None, log=print) -> pd.DataFrame:
    K = keys(ctx)
    hist = [e for e in E.EXPERTS if e.source == "history"]
    kick = dict(zip(ctx.game_id, ctx.kickoff))
    frames = []
    for q in E.QUESTIONS:
        X, y, ok, m = question_frame(ctx, q, selected)
        app = {e.name: E.applies(e, ctx) for e in hist}
        window = ok & ctx.season.ge(WARMUP_FROM)
        P = pd.DataFrame(np.nan, index=ctx.index, columns=[f"x_{e.name}" for e in E.EXPERTS])
        for k in sorted(K[window].unique()):
            tr = ok & ctx.season.ge(TRAIN_FROM) & (K < k)
            te = window & (K == k)
            for e in hist:
                if q not in e.questions or (e.name == "all_in" and k < SCORE_FROM * 100):
                    continue
                a_te = te & app[e.name]
                if not a_te.any():
                    continue
                mdl = fit_expert(e, q, X, y, m, tr & app[e.name], selected)
                if mdl is not None:
                    P.loc[a_te, f"x_{e.name}"] = mdl.predict(X.loc[a_te], m[a_te].to_numpy())
        if q == "moneyline" and markets is not None and len(markets):
            mg = pd.Series(m.to_numpy(), index=ctx.game_id)
            fc = E.forward_calls(markets, ctx.game_id[window], mg, before=kick)
            gid_to_idx = pd.Series(ctx.index, index=ctx.game_id)
            for name, d in fc.items():
                for gid, (p, _) in d.items():
                    P.at[gid_to_idx[gid], f"x_{name}"] = p
        f = ctx.loc[window, ["game_id", "season", "week", "kickoff", "home", "away"]].copy()
        f["key"] = K[window]
        f["question"] = q
        f["y"] = y[window]
        f["m"] = m[window]
        frames.append(pd.concat([f, P.loc[window]], axis=1))
        log(f"replay: {q} {int(window.sum())} games")
    return pd.concat(frames, ignore_index=True)


def nudges(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Expert nudges in log-odds (0 when quiet), which experts spoke, and their names."""
    names = [e.name for e in E.EXPERTS]
    P = table[[f"x_{n}" for n in names]].to_numpy(float)
    spoke = np.isfinite(P)
    Pc = np.clip(np.where(spoke, P, 0.5), 1e-4, 1 - 1e-4)
    D = np.where(spoke, np.log(Pc / (1 - Pc)) - table.m.to_numpy(float)[:, None], 0.0)
    return D, spoke, names


# ---------------------------------------------------------------------------
# Trust: one weight per expert, at least 0, shrunk toward 0
# ---------------------------------------------------------------------------

def fit_weights(D: np.ndarray, spoke: np.ndarray, y: np.ndarray, m: np.ndarray, live: np.ndarray) -> np.ndarray:
    k = D.shape[1]
    w = np.zeros(k)
    active = [j for j in range(k) if live[j] and spoke[:, j].sum() >= MIN_ROWS
              and np.mean(D[spoke[:, j], j] ** 2) > 1e-10 and own_gain(D, spoke, y, m, j) > 0]
    if not active or len(y) == 0:
        return w
    lam_all = {j: 0.25 * PRIOR_GAMES * float(np.mean(D[spoke[:, j], j] ** 2)) for j in active}
    while active:
        A = D[:, active]
        lam = np.array([lam_all[j] for j in active])
        b = np.zeros(len(active))
        for _ in range(60):
            p = sig(m + A @ b)
            g = A.T @ (p - y) + lam * b
            H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(lam)
            step = np.linalg.solve(H, g)
            b -= step
            if np.max(np.abs(step)) < 1e-8:
                break
        if (b >= 0).all():
            w[active] = np.minimum(b, MAX_W)
            return w
        active.pop(int(np.argmin(b)))  # drop the expert pushing the wrong way, refit
    return w


def own_gain(D, spoke, y, m, j) -> float:
    """How much an expert's own calls beat the market on the rows it spoke on."""
    s = spoke[:, j]
    return float((_ll(y[s], sig(m[s])) - _ll(y[s], sig(m[s] + D[s, j]))).mean())


def live_mask(names) -> np.ndarray:
    return np.array([E.BY_NAME[n].status == "live" for n in names])


def combine(m: np.ndarray, D: np.ndarray, spoke: np.ndarray, w: np.ndarray, q: str, names):
    """Brain chance and confidence flag for each row."""
    p = sig(m + D @ w)
    base = sig(m)
    delta = p - base
    trusted = (w >= TRUSTED)[None, :] & spoke
    s = np.sign(delta)[:, None]
    agree = trusted & (np.sign(D) == s) & (np.abs(D) > 1e-9)
    oppose = trusted & (np.sign(D) == -s) & (np.abs(D) >= OPPOSE)
    conf = (np.abs(delta) >= EDGE) & (agree.sum(1) >= 2) & (oppose.sum(1) == 0)
    ag = [";".join(n for n, a in zip(names, row) if a) for row in agree]
    op = [";".join(n for n, a in zip(names, row) if a) for row in oppose]
    return p, conf, ag, op


def brain_replay(table: pd.DataFrame, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk forward week by week: weights from earlier weeks only, then this week's picks."""
    out, hist = [], []
    for q in E.QUESTIONS:
        t = table[(table.question == q) & table.y.notna()].sort_values("key").reset_index(drop=True)
        D, spoke, names = nudges(t)
        live = live_mask(names)
        y, m, K = t.y.to_numpy(float), t.m.to_numpy(float), t.key.to_numpy()
        res = pd.DataFrame(index=t.index, columns=["brain", "confident", "agree", "oppose"], dtype=object)
        for k in sorted(set(K[K >= SCORE_FROM * 100])):
            tr, te = K < k, K == k
            w = fit_weights(D[tr], spoke[tr], y[tr], m[tr], live)
            p, conf, ag, op = combine(m[te], D[te], spoke[te], w, q, names)
            idx = np.where(te)[0]
            res.loc[idx, "brain"] = p
            res.loc[idx, "confident"] = conf
            res.loc[idx, "agree"] = ag
            res.loc[idx, "oppose"] = op
            hist += [{"question": q, "key": int(k), "expert": n, "w": round(float(x), 4)} for n, x in zip(names, w)]
        out.append(pd.concat([t, res], axis=1))
        log(f"brain replay: {q} done")
    return pd.concat(out, ignore_index=True), pd.DataFrame(hist)


def current_weights(table: pd.DataFrame) -> dict:
    out = {}
    for q in E.QUESTIONS:
        t = table[(table.question == q) & table.y.notna()]
        D, spoke, names = nudges(t)
        w = fit_weights(D, spoke, t.y.to_numpy(float), t.m.to_numpy(float), live_mask(names))
        out[q] = {n: round(float(x), 4) for n, x in zip(names, w)}
    return out


# ---------------------------------------------------------------------------
# Scoreboard
# ---------------------------------------------------------------------------

def _ll(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _gain(y, p, m):
    """Log loss saved per game vs the market, x100 (positive = beats the market)."""
    g = (_ll(y, sig(m)) - _ll(y, p)) * 100
    n = len(g)
    return {"n": int(n), "gain": round(float(g.mean()), 3) if n else None,
            "se": round(float(g.std(ddof=1) / np.sqrt(n)), 3) if n > 1 else None}


def _payout(ml):
    """Profit per 1 unit staked at American odds."""
    ml = np.asarray(ml, float)
    return np.where(ml > 0, ml / 100, 100 / np.abs(ml))


def scoreboard(br: pd.DataFrame, hist_w: pd.DataFrame, weights_now: dict, ctx: pd.DataFrame) -> dict:
    s = br[br.brain.notna()].copy()
    s["brain"] = s.brain.astype(float)
    s["confident"] = s.confident.astype(bool)
    ml_odds = ctx.set_index("game_id")[["home_moneyline", "away_moneyline"]]
    out = {"meta": {"built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "score_from": SCORE_FROM, "warmup_from": WARMUP_FROM, "prior_games": PRIOR_GAMES,
                    "trusted": TRUSTED, "edge": EDGE, "experts_version": E.VERSION,
                    "variables_version": V.VERSION},
           "questions": {}}
    for q in E.QUESTIONS:
        t = s[s.question == q]
        y, m, p = t.y.to_numpy(float), t.m.to_numpy(float), t.brain.to_numpy(float)
        base = sig(m)
        r = {"n": int(len(t)), "brain_logloss": round(float(_ll(y, p).mean()), 4),
             "market_logloss": round(float(_ll(y, base).mean()), 4), "brain_vs_market": _gain(y, p, m),
             "brain_acc": round(float(((p >= 0.5) == (y > 0.5)).mean()), 4)}
        if q == "moneyline":
            r["market_acc"] = round(float(((base >= 0.5) == (y > 0.5)).mean()), 4)
        r["by_season"] = {}
        for season, z in t.groupby("season"):
            yy, mm, pp = z.y.to_numpy(float), z.m.to_numpy(float), z.brain.to_numpy(float)
            r["by_season"][int(season)] = {"n": int(len(z)), "vs_market": _gain(yy, pp, mm)["gain"],
                                           "acc": round(float(((pp >= 0.5) == (yy > 0.5)).mean()), 4)}
        # Confident picks: the side the brain likes more than the market does.
        c = t[t.confident]
        cy, cm, cp = c.y.to_numpy(float), c.m.to_numpy(float), c.brain.to_numpy(float)
        home_side = cp > sig(cm)
        won = np.where(home_side, cy == 1, cy == 0)
        conf = {"n": int(len(c)), "won": int(won.sum()),
                "expected_by_market": round(float(np.where(home_side, sig(cm), 1 - sig(cm)).mean()), 4) if len(c) else None,
                "expected_by_brain": round(float(np.where(home_side, cp, 1 - cp).mean()), 4) if len(c) else None}
        if q == "moneyline" and len(c):
            odds = ml_odds.reindex(c.game_id)
            pay = np.where(home_side, _payout(odds.home_moneyline), _payout(odds.away_moneyline))
            okp = np.isfinite(pay)
            profit = np.where(won, pay, -1.0)[okp]
            conf["roi"] = round(float(profit.mean()), 4) if okp.any() else None
        elif len(c):
            conf["roi_at_110"] = round(float(np.where(won, 100 / 110, -1.0).mean()), 4)
        r["confident"] = conf
        if q != "moneyline":
            side_won = ((p >= 0.5) == (y > 0.5))
            r["all_picks_hit"] = round(float(side_won.mean()), 4)
        # Each expert on the games it spoke about.
        ex = {}
        last_keys = sorted(t.key.unique())[-8:]
        for e in E.EXPERTS:
            if q not in e.questions:
                continue
            col = f"x_{e.name}"
            z = t[t[col].notna()]
            g_all = _gain(z.y.to_numpy(float), z[col].to_numpy(float), z.m.to_numpy(float))
            z8 = z[z.key.isin(last_keys)]
            g8 = _gain(z8.y.to_numpy(float), z8[col].to_numpy(float), z8.m.to_numpy(float))
            w_then = hist_w[(hist_w.question == q) & (hist_w.expert == e.name)].sort_values("key")
            ex[e.name] = {"label": e.label, "status": e.status, "source": e.source, **g_all,
                          "last8_gain": g8["gain"], "last8_n": g8["n"],
                          "weight": weights_now[q].get(e.name, 0.0),
                          "weight_8wk_ago": float(w_then.w.iloc[-9]) if len(w_then) >= 9 else None,
                          "verdict": verdict(g_all)}
        r["experts"] = ex
        out["questions"][q] = r
    return out


def verdict(g: dict) -> str:
    if not g["n"] or g["n"] < 50 or g["gain"] is None:
        return "too few games"
    if g["se"] and g["gain"] > 2 * g["se"]:
        return "beats the market"
    if g["gain"] > 0:
        return "maybe helps"
    return "doesn't help yet"


def proposals(ctx: pd.DataFrame, selected: dict) -> list[dict]:
    """Variables no expert uses yet, each tried as a one-variable expert (season by season)."""
    used = {v for e in E.EXPERTS for v in e.variables} | {"line", "spread_size", "total_line"}
    out = []
    K = ctx.season
    for q in E.QUESTIONS:
        bet = BETS[q]
        cands = [v for v in bet.USES if v not in used and v in V.REGISTRY and V.REGISTRY[v].kind == "game"]
        if not cands:
            continue
        X = V.game_matrix(ctx, cands)
        y, ok = bet.target(ctx)
        m = market_logit(ctx, q)
        ok = ok.fillna(False).astype(bool) & m.notna()
        for v in cands:
            ps, ys, ms = [], [], []
            for season in sorted(ctx.season[ok & K.ge(SCORE_FROM)].unique()):
                tr, te = ok & K.between(TRAIN_FROM, season - 1), ok & K.eq(season)
                mdl = Logit([v], ridge=EXPERT_RIDGE, intercept=False).fit(X.loc[tr], y[tr].to_numpy(), offset=m[tr].to_numpy())
                ps.append(mdl.predict(X.loc[te], m[te].to_numpy()))
                ys.append(y[te].to_numpy())
                ms.append(m[te].to_numpy())
            if ps:
                g = _gain(np.concatenate(ys), np.concatenate(ps), np.concatenate(ms))
                out.append({"question": q, "variable": v, "label": V.label(v), **g, "verdict": verdict(g)})
    return sorted(out, key=lambda r: -(r["gain"] or -9))


def review_md(sb: dict, props: list[dict]) -> str:
    L = ["# Weekly review: the experts' scoreboard", "",
         f"Built {sb['meta']['built']}. Every number here comes from calls made the week before each game, "
         f"using only games already played. The brain is scored from the {SCORE_FROM} season on.", "",
         "**How to read it:** *vs market* is the log loss saved per game against the betting market, times 100. "
         "Above 0 means the chances were better than the market's; the market is hard to beat, so even +0.3 is good. "
         "*±* is the uncertainty: a gain bigger than twice it is probably real.", ""]
    for q, r in sb["questions"].items():
        L += [f"## {E.QUESTION_LABEL[q]}", ""]
        bm = r["brain_vs_market"]
        line = f"Brain vs market over {r['n']} games: {bm['gain']:+.2f} (± {bm['se']:.2f}). Picks right {r['brain_acc']:.1%}"
        if "market_acc" in r:
            line += f", market favorite right {r['market_acc']:.1%}"
        elif "all_picks_hit" in r:
            line += " (52.4% breaks even at -110)"
        L += [line + ".", ""]
        c = r["confident"]
        if c["n"]:
            txt = (f"Confident picks: {c['won']} of {c['n']} won ({c['won'] / c['n']:.1%}); "
                   f"the market expected {c['expected_by_market']:.1%}, the brain {c['expected_by_brain']:.1%}")
            if c.get("roi") is not None:
                txt += f"; return per bet at the real odds {c['roi']:+.1%}"
            if c.get("roi_at_110") is not None:
                txt += f"; return per bet at -110 {c['roi_at_110']:+.1%}"
            L += [txt + ".", ""]
        else:
            L += ["No confident picks yet.", ""]
        L += ["| Expert | Status | Games | vs market | ± | Last 8 weeks | Trust now | 8 weeks ago | Verdict |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|"]
        for name, x in sorted(r["experts"].items(), key=lambda kv: -(kv[1]["gain"] if kv[1]["gain"] is not None else -9)):
            f = lambda v, fmt: "" if v is None else format(v, fmt)
            L.append(f"| {x['label']} | {x['status']}{' (from now on)' if x['source'] == 'forward' else ''} | {x['n']} | "
                     f"{f(x['gain'], '+.2f')} | {f(x['se'], '.2f')} | {f(x['last8_gain'], '+.2f')} | "
                     f"{x['weight']:.2f} | {f(x['weight_8wk_ago'], '.2f')} | {x['verdict']} |")
        L += ["", "By season: " + ", ".join(f"{s} {v['vs_market']:+.2f}" for s, v in r["by_season"].items()), ""]
    L += ["## Proposed experts", "",
          "Variables no expert uses yet, each tried on its own the same honest way. "
          "A promising one gets added as a trial expert: it makes calls and gets scored, but has no say until it proves itself.", ""]
    good = [p for p in props if p["gain"] is not None and p["gain"] > 0]
    if good:
        L += ["| Question | Idea | Games | vs market | ± | Verdict |", "|---|---|---:|---:|---:|---|"]
        for p in good[:10]:
            L.append(f"| {E.QUESTION_LABEL[p['question']]} | {p['label']} | {p['n']} | {p['gain']:+.2f} | {p['se']:.2f} | {p['verdict']} |")
    else:
        L += ["None of the unused variables helps on its own right now."]
    L += ["", "Ideas waiting on a data source:", ""]
    L += [f"- **{n}:** {d}" for n, d in E.WAITING_ON_DATA]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Live calls for the asked games
# ---------------------------------------------------------------------------

def _fmt(v: float) -> str:
    if not np.isfinite(v):
        return "n/a"
    a = abs(v)
    return f"{v:+.0f}" if a >= 10 else f"{v:+.1f}" if a >= 1 else f"{v:+.2f}"


def _why(mdl: Logit, X_row: pd.DataFrame, q: str, home: str, away: str) -> str:
    """The two variables that moved this expert most, with their values and which way they pushed."""
    push = mdl.drivers(X_row)[0]
    vals = X_row[mdl.names].to_numpy(float)[0]
    parts = []
    for i in np.argsort(-np.abs(push)):
        if len(parts) == 2 or abs(push[i]) < 0.01:
            break
        if not np.isfinite(vals[i]) or abs(vals[i]) < 1e-9:
            continue  # a zero (no bye, not rivals...) isn't a reason worth showing
        toward = ("over" if push[i] > 0 else "under") if q == "totals" else (home if push[i] > 0 else away)
        parts.append(f"{V.label(mdl.names[i])} {_fmt(vals[i])} \u2192 {toward}")
    return "; ".join(parts) or "nothing stands out, stays near the market"


def live_calls(ctx: pd.DataFrame, idx, selected: dict, markets: pd.DataFrame | None,
               weights: dict) -> list[dict]:
    """For each asked game and question: every expert's call and the brain's pick."""
    hist = [e for e in E.EXPERTS if e.source == "history"]
    names = [e.name for e in E.EXPERTS]
    out = []
    for q in E.QUESTIONS:
        X, y, ok, m = question_frame(ctx, q, selected)
        train = ok & ctx.season.ge(TRAIN_FROM)
        models = {}
        for e in hist:
            if q in e.questions:
                models[e.name] = (fit_expert(e, q, X, y, m, train & E.applies(e, ctx), selected), E.applies(e, ctx))
        fc = {}
        if q == "moneyline":
            mg = pd.Series(m.to_numpy(), index=ctx.game_id)
            fc = E.forward_calls(markets, ctx.game_id[idx], mg,
                                 before=dict(zip(ctx.game_id[idx], ctx.kickoff[idx])))
        w = np.array([weights.get(q, {}).get(n, 0.0) for n in names])
        for i in idx:
            r = ctx.loc[i]
            if not np.isfinite(m[i]):
                continue
            calls, P = [], np.full(len(names), np.nan)
            for j, e in enumerate(E.EXPERTS):
                if q not in e.questions:
                    continue
                c = {"expert": e.name, "label": e.label, "status": e.status, "p": None, "why": ""}
                if e.source == "history":
                    mdl, app = models.get(e.name, (None, None))
                    if mdl is not None and bool(app[i]):
                        p = float(mdl.predict(X.loc[[i]], np.array([m[i]]))[0])
                        P[j] = p
                        c.update(p=p, why=_why(mdl, X.loc[[i]], q, r.home, r.away))
                    else:
                        c["why"] = f"quiet: speaks {e.when}" if e.when else "quiet: not enough history"
                else:
                    hit = fc.get(e.name, {}).get(r.game_id)
                    if hit:
                        P[j] = hit[0]
                        c.update(p=hit[0], why=hit[1])
                    else:
                        c["why"] = f"quiet: speaks {e.when}"
                calls.append(c)
            spoke = np.isfinite(P)[None, :]
            Pc = np.clip(np.where(spoke[0], P, 0.5), 1e-4, 1 - 1e-4)
            D = np.where(spoke[0], np.log(Pc / (1 - Pc)) - m[i], 0.0)[None, :]
            p, conf, ag, op = combine(np.array([m[i]]), D, spoke, w, q, names)
            for c in calls:
                j = names.index(c["expert"])
                c["nudge"] = round(float(D[0, j]), 4) if spoke[0, j] else None
                c["weight"] = float(w[j])
            out.append({"i": i, "question": q, "market": float(sig(m[i])), "p": float(p[0]),
                        "confident": bool(conf[0]), "agree": ag[0], "oppose": op[0], "calls": calls})
    return out


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), indent=1, allow_nan=False) + "\n")


def clean(o):
    """JSON-safe: NaN and infinity become null, numpy numbers become plain numbers."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o
