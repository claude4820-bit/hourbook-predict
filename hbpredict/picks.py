"""The pick log, the per-game journal, and the file Hourbook reads.

ask.txt lists the games Ram wants (one per line, "AWAY @ HOME", or "week" for
the next 7 days). Each run, every asked game that hasn't kicked off gets fresh
calls from every expert and a pick from the brain for each question (who
wins, spread, total).

- log/picks.csv: one row per game and question (the brain's pick).
- log/experts.csv: one row per game, question and expert that spoke.
Rows are updated until kickoff, then frozen, then scored once the result is
in. first_made_at/first_p keep the first call and made_at the last one, so
every logged pick is provably from before the game.

Closing-line tracking: first_line/first_market_p keep the line when the first
call was made, close_line/close_market_p the closing line once the game is
played, and clv how far the line moved toward the side the first call leaned to
(points for spread and over/under, percentage points of win chance for who wins).
A line that keeps moving toward our calls is the fastest sign of a real edge,
long before win-loss records mean anything.
- journal/<season>/week-<NN>/<AWAY>-at-<HOME>.md: every expert's call and
  reasoning for one game, and the result once it's played.

Over/under is called by the weather and injuries model (totals_model.py) unless
method.json says "brain". The brain's own totals call is still logged, as the
expert "brain", so the old way keeps a live record too.
"""
from __future__ import annotations

import re
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import brain as B
from . import experts as E
from . import kalshi
from . import totals_model as TM
from . import variables as V

ALIASES = {"LAR": "LA", "STL": "LA", "WSH": "WAS", "JAC": "JAX", "LVR": "LV", "OAK": "LV",
           "SD": "LAC", "SFO": "SF", "GNB": "GB", "KAN": "KC", "NWE": "NE", "NOR": "NO", "TAM": "TB"}

PICK_COLS = ["game_id", "espn", "season", "week", "kickoff", "home", "away", "question", "line",
             "market_p", "kalshi_p", "p", "pick", "lean", "flag", "agree", "oppose",
             "first_made_at", "first_p", "made_at", "version", "y", "hit", "ll_brain", "ll_market", "scored_at",
             "first_line", "first_market_p", "close_line", "close_market_p", "clv"]
EXPERT_COLS = ["game_id", "kickoff", "question", "expert", "status", "p", "nudge", "weight", "why",
               "first_made_at", "first_p", "made_at", "y", "ll", "ll_market", "scored_at"]
EASTERN = ZoneInfo("America/New_York")


def now_utc() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").floor("s")


def iso(t) -> str:
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def read_ask(path: Path) -> tuple[list[tuple[str, str]], bool, list[str]]:
    """Returns (games as (away, home)), whether 'week' was asked, and lines it couldn't read."""
    games, week, bad = [], False, []
    if not path.exists():
        return games, week, bad
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip().upper()
        if not line:
            continue
        if line in ("WEEK", "ALL"):
            week = True
            continue
        m = re.match(r"^([A-Z]{2,3})\s*(?:@|AT|VS\.?|V)\s*([A-Z]{2,3})$", line)
        if not m:
            bad.append(raw.strip())
            continue
        a, h = (ALIASES.get(x, x) for x in m.groups())
        games.append((a, h))
    return games, week, bad


def asked_rows(ctx: pd.DataFrame, asked, week: bool, now: pd.Timestamp) -> tuple[pd.Index, list[str]]:
    """Index of upcoming games that were asked about (next 10 days)."""
    up = ctx[(~ctx.played) & (ctx.kickoff > now) & (ctx.kickoff < now + pd.Timedelta(days=10))]
    idx, missing = [], []
    if week:
        idx += list(up[up.kickoff < now + pd.Timedelta(days=7)].index)
    for a, h in asked:
        m = up[((up.away == a) & (up.home == h)) | ((up.away == h) & (up.home == a))]
        if len(m):
            idx.append(m.index[0])
        else:
            missing.append(f"{a} @ {h}")
    return pd.Index(sorted(set(idx))), missing


def pick_text(q: str, p: float, home: str, away: str, line) -> str:
    if q == "moneyline":
        return home if p >= 0.5 else away
    if line is None or not np.isfinite(line):
        return ""
    if q == "spread":
        # spread_line is the home team's expected margin, so home gets -line points.
        return f"{home} {-line:+g}" if p >= 0.5 else f"{away} {line:+g}"
    return f"{'over' if p >= 0.5 else 'under'} {line:g}"


def apply_totals(calls: list[dict], model_calls: dict, ctx: pd.DataFrame, trial: dict | None = None) -> list[dict]:
    """Over/under from the weather and injuries model. The brain's call stays on record as the
    expert "brain" (no say in the pick), so the old way keeps being scored. trial: the starting-QB
    trial model's calls, logged the same way."""
    out = []
    for c in calls:
        tm = model_calls.get(ctx.game_id[c["i"]]) if c["question"] == "totals" else None
        if tm is None:
            out.append(c)
            continue
        lo = lambda p: float(np.log(min(max(p, 1e-4), 1 - 1e-4) / (1 - min(max(p, 1e-4), 1 - 1e-4))))
        old = {"expert": "brain", "label": "Brain (the old way)", "status": "trial", "p": c["p"],
               "why": "the blend of the experts below", "nudge": round(lo(c["p"]), 4), "weight": 0.0}
        new = {"expert": TM.NAME, "label": TM.LABEL, "status": "live", "p": tm["p"], "why": tm["why"],
               "nudge": round(lo(tm["p"]), 4), "weight": 1.0}
        extra = []
        tq = (trial or {}).get(ctx.game_id[c["i"]])
        if tq is not None:
            extra = [{"expert": TM.TRIAL, "label": TM.TRIAL_LABEL, "status": "trial", "p": tq["p"],
                      "why": tq["why"], "nudge": round(lo(tq["p"]), 4), "weight": 0.0}]
        out.append({**c, "p": tm["p"], "confident": bool(tm["confident"]), "agree": TM.NAME, "oppose": "",
                    "calls": [new] + extra + [old] + c["calls"], "method": TM.NAME})
    return out


def calls_to_rows(ctx: pd.DataFrame, calls: list[dict], kalshi_now: dict, tag: str) -> tuple[list[dict], list[dict]]:
    picks, exps = [], []
    for c in calls:
        r = ctx.loc[c["i"]]
        q = c["question"]
        line = r.total_line if q == "totals" else r.spread_line
        line = None if pd.isna(line) else float(line)
        lean = ""
        if q == "moneyline" and abs(c["p"] - c["market"]) >= 0.005:
            lean = r.home if c["p"] > c["market"] else r.away
        picks.append({
            "game_id": r.game_id, "espn": r.espn, "season": int(r.season), "week": int(r.week),
            "kickoff": iso(r.kickoff), "home": r.home, "away": r.away, "question": q, "line": line,
            "market_p": round(c["market"], 4), "kalshi_p": kalshi_now.get(r.game_id) if q == "moneyline" else None,
            "p": round(c["p"], 4), "pick": pick_text(q, c["p"], r.home, r.away, line), "lean": lean,
            "flag": "confident" if c["confident"] else "low", "agree": c["agree"], "oppose": c["oppose"],
            "version": tag + (f"-{c['method']}" if c.get("method") else ""),
        })
        for x in c["calls"]:
            if x["p"] is None:
                continue
            exps.append({"game_id": r.game_id, "kickoff": iso(r.kickoff), "question": q, "expert": x["expert"],
                         "status": x["status"], "p": round(x["p"], 4), "nudge": x["nudge"],
                         "weight": round(x["weight"], 4), "why": x["why"]})
    return picks, exps


def load(path: Path, cols: list[str]) -> pd.DataFrame:
    if path.exists():
        d = pd.read_csv(path, dtype={"espn": str, "y": str, "agree": str, "oppose": str, "lean": str,
                                     "scored_at": str, "why": str})
        for c in cols:
            if c not in d.columns:
                d[c] = np.nan
        return d[cols]
    return pd.DataFrame(columns=cols)


def upsert(log: pd.DataFrame, new: list[dict], key: list[str], asked_ids: set[str], now: pd.Timestamp,
           cols: list[str]) -> pd.DataFrame:
    """Add or refresh rows for games that haven't kicked off. Kicked-off rows never change."""
    stamp = iso(now)
    log = log.copy()
    if len(log):
        ko = pd.to_datetime(log.kickoff, utc=True)
        # A game taken off the list before kickoff leaves the log (it was never a final pick).
        keep = ~((ko > now) & ~log.game_id.isin(asked_ids))
        if "expert" in key:
            # An expert that has gone quiet since its last call (before kickoff) drops out too.
            fresh = {tuple(r[k] for k in key) for r in new}
            now_quiet = [(ko_ > now) and (tuple(v) not in fresh)
                         for ko_, v in zip(ko, log[key].itertuples(index=False))]
            keep &= ~pd.Series(now_quiet, index=log.index)
        log = log[keep]
    existing = {tuple(v): i for i, v in zip(log.index, log[key].itertuples(index=False))}
    adds = []
    for r in new:
        if pd.Timestamp(r["kickoff"]) <= now:
            continue  # never write a call at or after kickoff
        k = tuple(r[c] for c in key)
        if k in existing:
            i = existing[k]
            for c, v in r.items():
                log.at[i, c] = v
            log.at[i, "made_at"] = stamp
        else:
            first = {f"first_{c}": r.get(c) for c in ("line", "market_p") if f"first_{c}" in cols}
            adds.append({**r, **first, "first_made_at": stamp, "first_p": r["p"], "made_at": stamp})
    if adds:
        add = pd.DataFrame(adds, columns=cols)
        log = pd.concat([log, add], ignore_index=True) if len(log) else add
    return log[cols].reset_index(drop=True)


def fill_first(picks: pd.DataFrame, markets: pd.DataFrame | None) -> pd.DataFrame:
    """For picks logged before first_line existed, take the line from the last market
    snapshot at or before the first call."""
    if markets is None or not len(markets) or not len(picks):
        return picks
    picks = picks.copy()
    need = picks.first_line.isna() & picks.first_made_at.notna()
    if not need.any():
        return picks
    m = markets.assign(_at=pd.to_datetime(markets["at"], utc=True))
    for i, r in picks[need].iterrows():
        d = m[(m.game_id == r.game_id) & (m._at <= pd.Timestamp(r.first_made_at))]
        if d.empty:
            continue
        z = d.iloc[-1]
        picks.at[i, "first_line"] = z.total_line if r.question == "totals" else z.spread_line
        picks.at[i, "first_market_p"] = z.line_home if r.question == "moneyline" else 0.5
    return picks


def clv(question: str, first_p, first_line, first_market_p, close_line, close_market_p):
    """How far the line moved toward the side the first call leaned to (negative: away from it).
    Spread and over/under in points; who wins in percentage points of the home team's chance."""
    try:
        fp = float(first_p)
        if question == "moneyline":
            a, b = float(first_market_p), float(close_market_p)
            side = 1.0 if fp >= a else -1.0
            v = side * (b - a) * 100
        else:
            a, b = float(first_line), float(close_line)
            side = 1.0 if fp >= 0.5 else -1.0
            v = side * (b - a)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(v) else round(v + 0.0, 2)


def outcome(g, q: str, line):
    """1.0/0.0 for the home side (home wins, home covers) or the over; 'push' on a tie."""
    if q == "moneyline":
        d = g.margin
    elif q == "spread":
        d = g.margin - float(line)
    else:
        d = g.points - float(line)
    return "push" if d == 0 else float(d > 0)


def _ll(y: float, p: float) -> float:
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return float(-np.log(p) if y == 1 else -np.log(1 - p))


def _scored(v) -> bool:
    return isinstance(v, str) and v not in ("", "nan")


def score(picks: pd.DataFrame, exps: pd.DataFrame, ctx: pd.DataFrame, now: pd.Timestamp):
    picks, exps = picks.copy(), exps.copy()
    for c in ("y", "scored_at"):
        picks[c] = picks[c].astype(object)
        exps[c] = exps[c].astype(object)
    games = ctx.set_index("game_id")
    done = {}
    for i, r in picks.iterrows():
        if _scored(r.scored_at):
            continue
        if r.game_id not in games.index or not games.loc[r.game_id].played:
            continue
        if r.question != "moneyline" and pd.isna(r.line):
            continue
        gm = games.loc[r.game_id]
        y = outcome(gm, r.question, r.line)
        lm = _ll(y, r.market_p) if r.question == "moneyline" and y != "push" else B.LN2
        picks.at[i, "close_line"] = gm.total_line if r.question == "totals" else gm.spread_line
        picks.at[i, "close_market_p"] = round(float(gm.market_prob), 4) if r.question == "moneyline" and pd.notna(
            gm.get("market_prob")) else (0.5 if r.question != "moneyline" else np.nan)
        picks.at[i, "clv"] = clv(r.question, r.first_p, r.first_line, r.first_market_p,
                                 picks.at[i, "close_line"], picks.at[i, "close_market_p"])
        picks.at[i, "scored_at"] = iso(now)
        picks.at[i, "y"] = y if y == "push" else str(int(y))
        if y != "push":
            picks.at[i, "hit"] = int((float(r.p) >= 0.5) == (y == 1))
            picks.at[i, "ll_brain"] = round(_ll(y, r.p), 5)
            picks.at[i, "ll_market"] = round(lm, 5)
        done[(r.game_id, r.question)] = (y, lm)
    for i, r in exps.iterrows():
        k = (r.game_id, r.question)
        if k not in done or _scored(r.scored_at):
            continue
        y, lm = done[k]
        exps.at[i, "scored_at"] = iso(now)
        exps.at[i, "y"] = y if y == "push" else str(int(y))
        if y != "push":
            exps.at[i, "ll"] = round(_ll(y, r.p), 5)
            exps.at[i, "ll_market"] = round(lm, 5)
    return picks, exps


def scorecard(picks: pd.DataFrame, exps: pd.DataFrame) -> dict:
    """The forward record: only calls logged before kickoff, scored after."""
    p = picks[pd.to_numeric(picks.ll_brain, errors="coerce").notna()].copy()
    out = {"scored": int(len(p)), "questions": {}}
    for q, x in p.groupby("question"):
        hits = x.hit.astype(float)
        conf = x[x.flag == "confident"]
        r = {"n": int(len(x)), "hits": int(hits.sum()),
             "vs_market": round(float((x.ll_market.astype(float) - x.ll_brain.astype(float)).mean() * 100), 3),
             "confident": {"n": int(len(conf)), "hits": int(conf.hit.astype(float).sum())}}
        if q == "moneyline":
            r["market_hits"] = int(((x.market_p.astype(float) >= 0.5) == (x.y.astype(str) == "1")).sum())
        c = pd.to_numeric(x.clv, errors="coerce").dropna()
        if len(c):
            r["closing_line"] = {"n": int(len(c)), "toward": int((c > 0).sum()), "against": int((c < 0).sum()),
                                 "avg": round(float(c.mean()), 2),
                                 "unit": "percentage points" if q == "moneyline" else "points"}
        ex = exps[(exps.question == q) & pd.to_numeric(exps.ll, errors="coerce").notna()]
        r["experts"] = {n: {"n": int(len(z)), "vs_market": round(float((z.ll_market.astype(float) - z.ll.astype(float)).mean() * 100), 3)}
                        for n, z in ex.groupby("expert")}
        out["questions"][q] = r
    return out


def _short_et(t) -> str:
    return pd.Timestamp(t).tz_convert(EASTERN).strftime("%a %b %-d, %-I:%M %p")


def _call_cell(r) -> str:
    """A call as it reads in the live table: the pick, its chance, and whether it's confident."""
    if r is None or not str(r.pick) or pd.isna(r.p):
        return ""
    cell = f"{r.pick} ({max(float(r.p), 1 - float(r.p)):.0%})"
    return f"**{cell}**" if r.flag == "confident" else cell


def upcoming_md(picks: pd.DataFrame | None) -> list[str]:
    """The calls still waiting for a result, one row per game, as they stand."""
    if picks is None or not len(picks):
        return []
    open_ = picks[picks.y.isna()]
    if not len(open_):
        return []
    L = ["## Calls waiting for a result", "",
         "The latest call for each game, saved before kickoff and frozen at kickoff. Bold is confident. "
         "Times are Eastern.", "",
         "| Game | Kickoff | Who wins | Spread | Over/under | First call |", "|---|---|---|---|---|---|"]
    for gid, g in open_.sort_values(["kickoff", "game_id"]).groupby("game_id", sort=False):
        by = {r.question: r for r in g.itertuples(index=False)}
        r0 = g.iloc[0]
        first = min(pd.Timestamp(x) for x in g.first_made_at.dropna()) if g.first_made_at.notna().any() else None
        L.append(f"| {r0.away} at {r0.home} | {_short_et(r0.kickoff)} | {_call_cell(by.get('moneyline'))} | "
                 f"{_call_cell(by.get('spread'))} | {_call_cell(by.get('totals'))} | "
                 f"{_short_et(first) if first is not None else ''} |")
    return L + [""]


def live_md(card: dict, now: pd.Timestamp, picks: pd.DataFrame | None = None) -> str:
    """reports/LIVE.md: the calls waiting for a result, then the record of calls made before
    kickoff and scored after."""
    L = ["# Live record", "",
         f"Built {iso(now)}. Only calls logged before kickoff count, scored once the game is played. "
         "*vs market* is the log loss saved per game against the market, times 100 (above 0 is better). "
         "*Closing line* is how the line moved between our first call and kickoff: a line that keeps "
         "moving toward our calls is the quickest sign of a real edge.", ""]
    L += upcoming_md(picks)
    qs = card.get("questions", {})
    if not card.get("scored"):
        L += ["No asked game has been played yet.", ""]
    for q in E.QUESTIONS:
        r = qs.get(q)
        if not r:
            continue
        L += [f"## {E.QUESTION_LABEL[q]}", "",
              f"{r['n']} games, {r['hits']} picks right ({r['hits'] / max(r['n'], 1):.0%}), "
              f"vs market {r['vs_market']:+.2f}. Confident picks: {r['confident']['hits']} of {r['confident']['n']}."]
        c = r.get("closing_line")
        if c:
            unit = "points" if c["unit"] == "points" else "points of win chance"
            L.append(f"Closing line: moved toward our first call {c['toward']} times, against it {c['against']}, "
                     f"average {c['avg']:+.2f} {unit} over {c['n']} games.")
        ex = r.get("experts", {})
        if q == "totals" and ex:
            rows = [(TM.LABEL + " (makes the call)", ex.get(TM.NAME)), (TM.TRIAL_LABEL, ex.get(TM.TRIAL)),
                    ("Brain (the old way)", ex.get("brain"))]
            rows = [(a, b) for a, b in rows if b]
            if rows:
                L += ["", "| Way | Games | vs market |", "|---|---:|---:|"]
                L += [f"| {a} | {b['n']} | {b['vs_market']:+.2f} |" for a, b in rows]
        L.append("")
    s = card.get("starters") or {}
    if s.get("checked"):
        L += ["## Starting-QB guess", "",
              f"{s['checked']} team-games checked: {s['changes']} new starters, {s['flagged']} flagged, "
              f"{s['right']} of the flags right.", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Journal
# ---------------------------------------------------------------------------

def journal_path(r) -> str:
    return f"journal/{int(r.season)}/week-{int(r.week):02d}/{r.away}-at-{r.home}.md"


def _pct(p) -> str:
    return "" if p is None or pd.isna(p) else f"{float(p):.0%}"


def _et(t) -> str:
    return pd.Timestamp(t).tz_convert(EASTERN).strftime("%a %b %-d, %-I:%M %p ET")


def _names(s) -> list[str]:
    return [E.BY_NAME[n].label for n in str(s).split(";") if n in E.BY_NAME]


def _by_model(r) -> bool:
    return r.question == "totals" and str(r.agree) == TM.NAME


def confidence_note(r) -> str:
    if _by_model(r):
        if r.flag == "confident":
            return f"Confident: the {TM.LABEL.lower()} is at least {TM.EDGE:.0%} away from the line."
        return f"Low confidence: within {TM.EDGE:.0%} of the line."
    if r.flag == "confident":
        return (f"Confident: the brain is at least {B.EDGE:.0%} away from the market and "
                f"{', '.join(_names(r.agree))} agree.")
    base = 0.5 if r.question != "moneyline" else float(r.market_p)
    if abs(float(r.p) - base) < B.EDGE:
        return f"Low confidence: within {B.EDGE:.0%} of the market."
    if _names(r.oppose):
        return f"Low confidence: {', '.join(_names(r.oppose))} pushes the other way."
    return "Low confidence: fewer than two trusted experts agree."


def clv_note(r) -> str:
    """One line on how the line moved between our first call and the close."""
    v = pd.to_numeric(r.get("clv"), errors="coerce")
    if pd.isna(v):
        return ""
    if r.question == "moneyline":
        a, b = _pct(r.first_market_p), _pct(r.close_market_p)
        span = f"the market's {r.home} chance went from {a} at our first call to {b} at kickoff"
    else:
        a, b = float(r.first_line), float(r.close_line)
        span = (f"the line went from {a:g} at our first call to {b:g} at kickoff" if r.question == "totals"
                else f"the line went from {r.home} {-a:+g} at our first call to {r.home} {-b:+g} at kickoff")
    if v == 0:
        return f"Closing line: {span}, no move."
    return f"Closing line: {span}, {'toward' if v > 0 else 'against'} our first call."


def journal_md(game_picks: pd.DataFrame, game_exps: pd.DataFrame, ctx_row, now: pd.Timestamp) -> str:
    r0 = game_picks.iloc[0]
    ko = pd.Timestamp(r0.kickoff)
    if ko <= now:
        when = f"Calls froze at kickoff. Last call {_et(r0.made_at)}, first {_et(r0.first_made_at)}."
    else:
        when = f"Calls update until kickoff. Last call {_et(r0.made_at)}, first {_et(r0.first_made_at)}."
    L = [f"# {r0.away} at {r0.home}, {int(r0.season)} week {int(r0.week)}", "",
         f"Kickoff {_et(ko)}. {when}", ""]
    if ctx_row is not None and bool(ctx_row.played):
        L += [f"**Final: {r0.away} {int(ctx_row.away_score)}, {r0.home} {int(ctx_row.home_score)}.**", ""]
    for q in E.QUESTIONS:
        x = game_picks[game_picks.question == q]
        if x.empty:
            continue
        r = x.iloc[0]
        L += [f"## {E.QUESTION_LABEL[q]}", ""]
        if q == "moneyline":
            m = f"Market: {r.home} {_pct(r.market_p)}"
            if pd.notna(r.kalshi_p):
                m += f", Kalshi {r.home} {_pct(r.kalshi_p)}"
            L.append(m + ".")
            last = f"Brain: {r.home} {_pct(r.p)}, pick **{r.pick}**."
            if isinstance(r.lean, str) and r.lean:
                last = last[:-1] + f", and it likes {r.lean} more than the market does."
        elif q == "spread":
            L.append(f"Line: {r.home} {-float(r.line):+g}, a coin flip by design.")
            last = f"Brain: {r.home} covers {_pct(r.p)}, pick **{r.pick}**."
        else:
            L.append(f"Line: {float(r.line):g} points, a coin flip by design.")
            who = TM.LABEL if _by_model(r) else "Brain"
            last = f"{who}: over {_pct(r.p)}, pick **{r.pick}**."
        if pd.notna(r.first_p) and abs(float(r.first_p) - float(r.p)) >= 0.005:
            last += f" First call was {_pct(r.first_p)}."
        L += [last, confidence_note(r), ""]
        if _scored(r.scored_at):
            if str(r.y) == "push":
                L += ["Result: push.", ""]
            else:
                better = float(r.ll_brain) < float(r.ll_market)
                L += [f"Result: {'hit' if int(float(r.hit)) else 'miss'}, and the brain's chance was "
                      f"{'better' if better else 'worse'} than the market's.", ""]
            moved = clv_note(r)
            if moved:
                L += [moved, ""]
        what = {"moneyline": f"{r.home} wins", "spread": f"{r.home} covers", "totals": "over"}[q]
        L += [f"| Expert | Trust | Chance {what} | Why |", "|---|---:|---:|---|"]
        ex = game_exps[game_exps.question == q].set_index("expert")
        for name, label in ((TM.NAME, TM.LABEL + " (makes the call)"), (TM.TRIAL, TM.TRIAL_LABEL),
                            ("brain", "Brain (the old way, for the record)")):
            if name in ex.index:
                z = ex.loc[name]
                res = ""
                if _scored(z.scored_at) and pd.notna(z.ll):
                    res = ", beat the market" if float(z.ll) < float(z.ll_market) else ", worse than the market"
                L.append(f"| {label} | {float(z.weight):.2f} | {_pct(z.p)}{res} | {z.why} |")
        for e in E.EXPERTS:
            if q not in e.questions:
                continue
            if e.name in ex.index:
                z = ex.loc[e.name]
                res = ""
                if _scored(z.scored_at) and pd.notna(z.ll):
                    res = ", beat the market" if float(z.ll) < float(z.ll_market) else ", worse than the market"
                L.append(f"| {e.label}{' (trial)' if e.status == 'trial' else ''} | {float(z.weight):.2f} | "
                         f"{_pct(z.p)}{res} | {z.why} |")
            else:
                L.append(f"| {e.label} | | quiet | Speaks {e.when or 'once it has enough history'}. |")
        L.append("")
    L += ["Trust is the weight the brain gives each expert, learned from how its past calls did against "
          "the market. The full scoreboard is in reports/REVIEW.md.", ""]
    if (game_picks.question.eq("totals") & game_picks.agree.astype(str).eq(TM.NAME)).any():
        L += [f"Over or under is called by the {TM.LABEL.lower()} (weather, injuries and scoring ratings), "
              "which beat the brain's blend in the overnight bake-off (reports/METHODS.md). "
              "The brain's call stays in the table for the record.", ""]
    return "\n".join(L)


def write_journal(root: Path, picks: pd.DataFrame, exps: pd.DataFrame, ctx: pd.DataFrame, now: pd.Timestamp):
    games = ctx.set_index("game_id")
    for gid, x in picks.groupby("game_id"):
        r = x.iloc[0]
        path = root / journal_path(r)
        path.parent.mkdir(parents=True, exist_ok=True)
        row = games.loc[gid] if gid in games.index else None
        text = journal_md(x, exps[exps.game_id == gid], row, now)
        if not path.exists() or path.read_text() != text:
            path.write_text(text)


# ---------------------------------------------------------------------------
# The file Hourbook reads
# ---------------------------------------------------------------------------

def public_json(picks: pd.DataFrame, exps: pd.DataFrame, card: dict, sb: dict | None, now: pd.Timestamp,
                missing: list[str], bad: list[str], root: Path | None = None,
                totals_record: dict | None = None) -> dict:
    """Asked games from the last 3 days onward."""
    ko = pd.to_datetime(picks.kickoff, utc=True) if len(picks) else pd.Series(dtype="datetime64[ns, UTC]")
    recent = picks[ko > now - pd.Timedelta(days=3)] if len(picks) else picks
    games = {}
    for _, r in recent.iterrows():
        g = games.get(r.game_id)
        if g is None:
            g = games[r.game_id] = {
                "id": r.game_id, "espn": str(r.espn), "kickoff": r.kickoff, "home": r.home, "away": r.away,
                "made_at": r.made_at, "frozen": bool(pd.Timestamp(r.kickoff) <= now),
                "journal": journal_path(r)}
            if root is not None:
                mv = kalshi.moves(root, r.game_id)
                if mv:
                    g["moves"] = mv
            ex = exps[(exps.game_id == r.game_id) & (exps.question == "moneyline")].copy()
            if len(ex):
                ex["push"] = (ex.weight.astype(float) * ex.nudge.astype(float)).abs()
                ex["size"] = ex.nudge.astype(float).abs()
                ex = ex.sort_values(["push", "size"], ascending=False).head(4)
                g["experts"] = [{"label": E.BY_NAME[z.expert].label if z.expert in E.BY_NAME else z.expert,
                                 "p": float(z.p), "trust": float(z.weight), "why": z.why}
                                for z in ex.itertuples()]
        g["made_at"] = max(g["made_at"], r.made_at)
        item = {"p": float(r.p), "pick": r.pick, "flag": r.flag,
                "line": None if pd.isna(r.line) else float(r.line)}
        if r.question == "moneyline":
            item["market"] = float(r.market_p)
            if pd.notna(r.kalshi_p):
                item["kalshi"] = float(r.kalshi_p)
            if isinstance(r.lean, str) and r.lean and r.lean != "nan":
                item["lean"] = r.lean
        if str(r.y) == "push":
            item["result"] = "push"
        elif pd.notna(pd.to_numeric(r.hit, errors="coerce")):
            item["result"] = "hit" if float(r.hit) == 1 else "miss"
        g[r.question] = item
    bt = None
    if sb:
        qs = sb["questions"]
        ml = qs["moneyline"]
        bt = {"from": sb["meta"]["score_from"],
              "moneyline": {"n": ml["n"], "brain_acc": ml["brain_acc"], "market_acc": ml.get("market_acc"),
                            "vs_market": ml["brain_vs_market"]["gain"],
                            "confident": {"n": ml["confident"]["n"], "won": ml["confident"]["won"]}},
              "spread": {"n": qs["spread"]["n"], "hit": qs["spread"].get("all_picks_hit")},
              "totals": {"n": qs["totals"]["n"], "hit": qs["totals"].get("all_picks_hit")}}
        if totals_record:
            bt["totals"] = {"n": totals_record["n"], "hit": totals_record.get("all_picks_hit"), "by": TM.NAME}
    return {
        "v": 2, "league": "nfl", "generated": iso(now),
        "games": sorted(games.values(), key=lambda g: g["kickoff"]),
        "record": card, "backtest": bt, "not_found": missing, "unreadable": bad,
    }


def run(ctx: pd.DataFrame, root: Path, selected: dict, weights: dict, markets: pd.DataFrame | None,
        kalshi_now: dict, sb: dict | None, now: pd.Timestamp | None = None, log=print,
        totals: dict | None = None) -> dict:
    """totals: {"method", "x" (totals_model.frame), "record"} to call over/under with the model;
    optional "starters" (starters.by_game) for the starting-QB trial and "starters_card"."""
    now = now or now_utc()
    asked, week, bad = read_ask(root / "ask.txt")
    idx, missing = asked_rows(ctx, asked, week, now)
    tag = f"e{E.VERSION}-v{V.VERSION}"
    calls = B.live_calls(ctx, idx, selected, markets, weights) if len(idx) else []
    use_model = bool(totals) and totals.get("method") == TM.NAME
    if use_model and calls:
        trial = TM.live_trial(ctx, idx, totals.get("x"), totals.get("starters") or {})
        calls = apply_totals(calls, TM.live(ctx, idx, totals.get("x")), ctx, trial)
    new_p, new_e = calls_to_rows(ctx, calls, kalshi_now, tag)
    ids = set(ctx.loc[idx, "game_id"])
    pp, ep = root / "log" / "picks.csv", root / "log" / "experts.csv"
    picks = upsert(load(pp, PICK_COLS), new_p, ["game_id", "question"], ids, now, PICK_COLS)
    exps = upsert(load(ep, EXPERT_COLS), new_e, ["game_id", "question", "expert"], ids, now, EXPERT_COLS)
    picks = fill_first(picks, markets)
    picks, exps = score(picks, exps, ctx, now)
    qord = {q: i for i, q in enumerate(E.QUESTIONS)}
    eord = {TM.NAME: -3, TM.TRIAL: -2, "brain": -1, **{e.name: i for i, e in enumerate(E.EXPERTS)}}
    picks = picks.assign(_q=picks.question.map(qord)).sort_values(["kickoff", "game_id", "_q"]).drop(columns="_q")
    exps = exps.assign(_q=exps.question.map(qord), _e=exps.expert.map(eord)).sort_values(
        ["kickoff", "game_id", "_q", "_e"]).drop(columns=["_q", "_e"])
    pp.parent.mkdir(parents=True, exist_ok=True)
    picks.to_csv(pp, index=False)
    exps.to_csv(ep, index=False)
    card = scorecard(picks, exps)
    if totals and totals.get("starters_card"):
        card["starters"] = totals["starters_card"]
    B.save_json(root / "log" / "scorecard.json", card)
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports" / "LIVE.md").write_text(live_md(card, now, picks))
    write_journal(root, picks, exps, ctx, now)
    pub = public_json(picks, exps, card, sb, now, missing, bad, root,
                      totals_record=totals.get("record") if use_model else None)
    B.save_json(root / "public" / "nfl.json", pub)
    log(f"picks: {len(idx)} asked games, {len(missing)} not found, {len(picks)} pick rows, "
        f"{len(exps)} expert rows, {card['scored']} scored")
    return pub
