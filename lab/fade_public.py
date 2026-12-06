"""Fade the public: does betting against where the crowd piles in make money?

Ram's question (Dec 6 2026): over the last two NFL seasons, bet against the side
the public bets, team by team and then across all teams, on spreads, totals,
moneylines and parlays. Does it win, and by what margin?

There is no free game-by-game history of real betting splits (share of bets and
of money on each side), so the public side is stood in for by well-known signs of
where casual money goes. Every rule below was written down before any result was
looked at, and none was changed afterwards:

  favourites            the public backs favourites          -> bet the underdog
  road favourites       ... most of all favourites on the road -> bet the home dog
  big favourites        ... and big favourites (7+ points)     -> bet the big dog
  popular teams         KC, DAL, PHI, SF, GB, PIT draw the most tickets
                                                               -> bet their opponent
  popular favourite     a popular team that is also favoured   -> bet the dog
  night favourite       favourites in stand-alone night games  -> bet the dog
  hot team              a team that won its last game by 14+   -> bet the opponent
  heavy public          a side with 3+ more of these signs than the other
                                                               -> bet the other side
  overs                 the public bets overs                 -> bet the under
  night overs           ... most of all in night games         -> night unders
  high totals           ... and on high totals (47+)           -> high-total unders

Moneylines use the same sides at the moneyline price, plus underdogs split by
price. Parlays take every 2-leg and 3-leg combination of one rule's bets within
the same week.

Lines and prices are nflverse's closing numbers (games.csv): the spread, total
and moneylines and the real juice on each side. Every result is shown at a flat
-110 and at the real price.

Windows: 2024 and 2025 (the two seasons asked about), then 2014-2023 and 2026 to
date to see whether anything holds outside those two years.

Run: python -m lab.fade_public [path/to/games.csv]
Writes reports/FADE_PUBLIC.md, reports/fade_public.json, reports/fade_public_teams.csv.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"

POPULAR = {"KC", "DAL", "PHI", "SF", "GB", "PIT"}
FRANCHISE = {"STL": "LA", "SD": "LAC", "OAK": "LV"}
BREAKEVEN_110 = 110 / 210  # 52.38%
WIN_110 = 100 / 110

WINDOWS = {
    "2024-25": (2024, 2025),
    "2014-23": (2014, 2023),
    "2026 so far": (2026, 2026),
}
MAIN = "2024-25"


# --------------------------------------------------------------------- data

def load(path: str | None) -> pd.DataFrame:
    src = path or (ROOT / "data" / "games.csv")
    if not Path(src).exists():
        src = GAMES_URL
    g = pd.read_csv(src, low_memory=False)
    g = g[g["season"] >= 2013].copy()
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(FRANCHISE)
    g = g.sort_values(["gameday", "gametime", "game_id"]).reset_index(drop=True)

    # last game's margin for each team (same season), known before kickoff
    last = {}
    prev_home, prev_away = [], []
    for r in g.itertuples():
        key_h, key_a = (r.season, r.home_team), (r.season, r.away_team)
        prev_home.append(last.get(key_h, np.nan))
        prev_away.append(last.get(key_a, np.nan))
        if pd.notna(r.result):
            last[key_h] = r.result
            last[key_a] = -r.result
    g["home_prev_margin"] = prev_home
    g["away_prev_margin"] = prev_away

    t = g["gametime"].fillna("13:00").astype(str)
    g["night"] = t >= "19:00"
    played = g["result"].notna() & g["spread_line"].notna() & g["total_line"].notna()
    return g[played & (g["season"] >= 2014)].reset_index(drop=True)


def american_profit(odds: float, outcome: str) -> float:
    """Profit on a 1-unit stake at American odds."""
    if outcome == "P":
        return 0.0
    if outcome == "L":
        return -1.0
    if pd.isna(odds):
        odds = -110
    return odds / 100 if odds > 0 else 100 / -odds


def decimal(odds: float) -> float:
    if pd.isna(odds):
        odds = -110
    return 1 + (odds / 100 if odds > 0 else 100 / -odds)


def fair_prob(own: float, other: float) -> float:
    """Market chance with the bookmaker's margin taken out."""
    a, b = 1 / decimal(own), 1 / decimal(other)
    return a / (a + b)


# --------------------------------------------------------------------- bets

def ats(r, side: str) -> str:
    """Result of a spread bet on 'home' or 'away'."""
    edge = r.result - r.spread_line  # >0 home covers
    if edge == 0:
        return "P"
    return "W" if (edge > 0) == (side == "home") else "L"


def su(r, side: str) -> str:
    if r.result == 0:
        return "P"
    return "W" if (r.result > 0) == (side == "home") else "L"


def ou(r, side: str) -> str:
    edge = r.total - r.total_line
    if edge == 0:
        return "P"
    return "W" if (edge > 0) == (side == "over") else "L"


def team_flags(r, side: str) -> int:
    """How many 'public' signs point at this side."""
    home = side == "home"
    fav_pts = r.spread_line if home else -r.spread_line
    team = r.home_team if home else r.away_team
    prev = r.home_prev_margin if home else r.away_prev_margin
    n = 0
    n += fav_pts > 0                 # favourite
    n += fav_pts >= 7                # big favourite
    n += (fav_pts > 0) and not home  # road favourite
    n += team in POPULAR             # popular team
    n += (fav_pts > 0) and r.night   # night favourite
    n += pd.notna(prev) and prev >= 14  # coming off a big win
    return int(n)


def public_side(r, rule: str) -> str | None:
    """Which side ('home'/'away'/'over') the public is taken to be on, or None."""
    fav = "home" if r.spread_line > 0 else "away" if r.spread_line < 0 else None
    if rule == "favourites":
        return fav
    if rule == "road favourites":
        return "away" if fav == "away" else None
    if rule == "big favourites":
        return fav if abs(r.spread_line) >= 7 else None
    if rule == "popular teams":
        hp, ap = r.home_team in POPULAR, r.away_team in POPULAR
        return "home" if hp and not ap else "away" if ap and not hp else None
    if rule == "popular favourite":
        side = public_side(r, "popular teams")
        return side if side and side == fav else None
    if rule == "night favourite":
        return fav if r.night else None
    if rule == "hot team":
        h = pd.notna(r.home_prev_margin) and r.home_prev_margin >= 14
        a = pd.notna(r.away_prev_margin) and r.away_prev_margin >= 14
        return "home" if h and not a else "away" if a and not h else None
    if rule == "heavy public":
        d = team_flags(r, "home") - team_flags(r, "away")
        return "home" if d >= 3 else "away" if d <= -3 else None
    if rule == "overs":
        return "over"
    if rule == "night overs":
        return "over" if r.night else None
    if rule == "high totals":
        return "over" if r.total_line >= 47 else None
    raise ValueError(rule)


OTHER = {"home": "away", "away": "home", "over": "under"}
SPREAD_RULES = ["favourites", "road favourites", "big favourites", "popular teams",
                "popular favourite", "night favourite", "hot team", "heavy public"]
TOTAL_RULES = ["overs", "night overs", "high totals"]
ML_RULES = ["favourites", "road favourites", "popular teams", "night favourite",
            "hot team", "heavy public"]
DOG_PRICE = [("dogs +100 to +149", 100, 149), ("dogs +150 to +249", 150, 249),
             ("dogs +250 and up", 250, 10_000)]


def build_bets(g: pd.DataFrame) -> pd.DataFrame:
    out = []
    for r in g.itertuples():
        base = dict(season=r.season, week=r.week, game_id=r.game_id,
                    home=r.home_team, away=r.away_team)
        for rule in SPREAD_RULES:
            pub = public_side(r, rule)
            if pub:
                bet = OTHER[pub]
                odds = r.home_spread_odds if bet == "home" else r.away_spread_odds
                out.append({**base, "market": "spread", "rule": rule, "side": bet,
                            "team": r.home_team if bet == "home" else r.away_team,
                            "faded": r.away_team if bet == "home" else r.home_team,
                            "outcome": ats(r, bet), "odds": odds, "fair": np.nan})
        for rule in TOTAL_RULES:
            if public_side(r, rule):
                out.append({**base, "market": "total", "rule": rule, "side": "under",
                            "team": "", "faded": "", "outcome": ou(r, "under"),
                            "odds": r.under_odds,
                            "fair": fair_prob(r.under_odds, r.over_odds)})
        if pd.notna(r.home_moneyline) and pd.notna(r.away_moneyline):
            for rule in ML_RULES:
                pub = public_side(r, rule)
                if pub:
                    bet = OTHER[pub]
                    own = r.home_moneyline if bet == "home" else r.away_moneyline
                    oth = r.away_moneyline if bet == "home" else r.home_moneyline
                    out.append({**base, "market": "moneyline", "rule": rule, "side": bet,
                                "team": r.home_team if bet == "home" else r.away_team,
                                "faded": r.away_team if bet == "home" else r.home_team,
                                "outcome": su(r, bet), "odds": own,
                                "fair": fair_prob(own, oth)})
            dog = "home" if r.home_moneyline > r.away_moneyline else "away"
            own = r.home_moneyline if dog == "home" else r.away_moneyline
            oth = r.away_moneyline if dog == "home" else r.home_moneyline
            for name, lo, hi in DOG_PRICE:
                if lo <= own <= hi:
                    out.append({**base, "market": "moneyline", "rule": name, "side": dog,
                                "team": r.home_team if dog == "home" else r.away_team,
                                "faded": r.away_team if dog == "home" else r.home_team,
                                "outcome": su(r, dog), "odds": own,
                                "fair": fair_prob(own, oth)})
    b = pd.DataFrame(out)
    b["profit_real"] = [american_profit(o, x) for o, x in zip(b["odds"], b["outcome"])]
    b["profit_110"] = b["outcome"].map({"W": WIN_110, "L": -1.0, "P": 0.0})
    return b


# --------------------------------------------------------------------- stats

def binom_tail(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    if n == 0:
        return float("nan")
    if k <= 0:
        return 1.0
    lp, lq = math.log(p), math.log(1 - p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
             for i in range(k, n + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def boot_roi(profit: np.ndarray, weeks: np.ndarray, reps: int = 4000, seed: int = 7):
    """95% range of ROI, resampling whole weeks (bets in one week move together)."""
    rng = np.random.default_rng(seed)
    uw = np.unique(weeks)
    idx = {w: np.where(weeks == w)[0] for w in uw}
    sums = np.array([profit[idx[w]].sum() for w in uw])
    cnts = np.array([len(idx[w]) for w in uw])
    picks = rng.integers(0, len(uw), size=(reps, len(uw)))
    rois = sums[picks].sum(1) / cnts[picks].sum(1)
    return float(np.percentile(rois, 2.5)), float(np.percentile(rois, 97.5))


def summarise(b: pd.DataFrame, boot: bool = True) -> dict:
    w, l, p = (b["outcome"] == "W").sum(), (b["outcome"] == "L").sum(), (b["outcome"] == "P").sum()
    n = int(w + l)
    d = dict(bets=int(len(b)), w=int(w), l=int(l), p=int(p),
             win=(w / n) if n else float("nan"),
             roi_110=b["profit_110"].mean() if len(b) else float("nan"),
             roi_real=b["profit_real"].mean() if len(b) else float("nan"),
             units_real=float(b["profit_real"].sum()))
    d["p_chance"] = binom_tail(int(w), n, 0.5)
    d["p_breakeven"] = binom_tail(int(w), n, BREAKEVEN_110)
    if b["fair"].notna().any():
        f = b.loc[b["outcome"] != "P", "fair"]
        exp_w = float(f.sum())
        sd = float(np.sqrt((f * (1 - f)).sum()))
        d["market_expected_win"] = exp_w / n if n else float("nan")
        d["z_vs_market"] = (w - exp_w) / sd if sd else float("nan")
    if boot and len(b) >= 10:
        wk = (b["season"].astype(str) + "-" + b["week"].astype(str)).to_numpy()
        d["roi_real_95"] = boot_roi(b["profit_real"].to_numpy(), wk)
    return d


def window(b: pd.DataFrame, name: str) -> pd.DataFrame:
    lo, hi = WINDOWS[name]
    return b[(b["season"] >= lo) & (b["season"] <= hi)]


# --------------------------------------------------------------------- parlays

def parlays(b: pd.DataFrame, legs: int) -> dict:
    """Every `legs`-leg combination of one rule's bets inside the same week."""
    tot_ret, tot_n, wins = 0.0, 0, 0
    tot_ret110 = 0.0
    week_sums, week_cnts = [], []
    for _, wk in b.groupby(["season", "week"]):
        if len(wk) < legs:
            continue
        ret = np.where(wk["outcome"] == "W", [decimal(o) for o in wk["odds"]],
                       np.where(wk["outcome"] == "P", 1.0, 0.0))
        ret110 = np.where(wk["outcome"] == "W", 1 + WIN_110,
                          np.where(wk["outcome"] == "P", 1.0, 0.0))
        s, s110, c, cw = 0.0, 0.0, 0, 0
        for combo in itertools.combinations(range(len(wk)), legs):
            r = float(np.prod(ret[list(combo)]))
            s += r - 1
            s110 += float(np.prod(ret110[list(combo)])) - 1
            c += 1
            cw += r > 0
        tot_ret += s; tot_ret110 += s110; tot_n += c; wins += cw
        week_sums.append(s); week_cnts.append(c)
    if not tot_n:
        return {}
    ws, wc = np.array(week_sums), np.array(week_cnts)
    rng = np.random.default_rng(11)
    picks = rng.integers(0, len(ws), size=(4000, len(ws)))
    rois = ws[picks].sum(1) / wc[picks].sum(1)
    return dict(parlays=tot_n, hit=wins / tot_n, roi_real=tot_ret / tot_n,
                roi_110=tot_ret110 / tot_n,
                roi_real_95=(float(np.percentile(rois, 2.5)), float(np.percentile(rois, 97.5))),
                share_weeks_up=float((ws > 0).mean()))


# --------------------------------------------------------------------- teams

def team_table(g: pd.DataFrame, b: pd.DataFrame, name: str) -> pd.DataFrame:
    lo, hi = WINDOWS[name]
    gg = g[(g["season"] >= lo) & (g["season"] <= hi)]
    rows = []
    teams = sorted(set(gg["home_team"]) | set(gg["away_team"]))
    sb = window(b[(b["market"] == "spread") & (b["rule"] == "favourites")], name)
    mb = window(b[(b["market"] == "moneyline") & (b["rule"] == "favourites")], name)
    for t in teams:
        mine = gg[(gg["home_team"] == t) | (gg["away_team"] == t)]
        fav = mine[((mine["home_team"] == t) & (mine["spread_line"] > 0)) |
                   ((mine["away_team"] == t) & (mine["spread_line"] < 0))]
        won = sum(1 for r in fav.itertuples()
                  if (r.result > 0) == (r.home_team == t) and r.result != 0)
        fade = sb[sb["faded"] == t]
        fade_ml = mb[mb["faded"] == t]
        s = summarise(fade, boot=False)
        m = summarise(fade_ml, boot=False)
        rows.append(dict(team=t, games=len(mine), favoured=len(fav), won_as_fav=won,
                         fade_w=s["w"], fade_l=s["l"], fade_p=s["p"], fade_win=s["win"],
                         fade_roi_110=s["roi_110"], fade_roi_real=s["roi_real"],
                         fade_p_breakeven=s["p_breakeven"],
                         fade_ml_w=m["w"], fade_ml_l=m["l"], fade_ml_roi=m["roi_real"]))
    return pd.DataFrame(rows).sort_values("fade_roi_110", ascending=False).reset_index(drop=True)


def team_persistence(g, b) -> dict:
    """Does a team that was good to fade in one season stay good to fade the next?"""
    sb = b[(b["market"] == "spread") & (b["rule"] == "favourites")]
    def by_team(season):
        x = sb[sb["season"] == season]
        return x.groupby("faded")["profit_110"].agg(["mean", "size"])
    out = {}
    pairs = [(s, s + 1) for s in range(2014, 2025)]
    cors = []
    for a, c in pairs:
        A, C = by_team(a), by_team(c)
        j = A.join(C, lsuffix="_a", rsuffix="_c", how="inner")
        j = j[(j["size_a"] >= 4) & (j["size_c"] >= 4)]
        cors.append(float(np.corrcoef(j["mean_a"], j["mean_c"])[0, 1]))
    out["season_to_next_corr"] = dict(zip([f"{a}->{c}" for a, c in pairs], cors))
    out["mean_corr"] = float(np.mean(cors))
    # Best five to fade in 2024-25 -> how did fading them go in 2026 so far?
    main = sb[sb["season"].between(2024, 2025)].groupby("faded")["profit_110"].agg(["mean", "size"])
    main = main[main["size"] >= 8].sort_values("mean", ascending=False)
    top5 = list(main.index[:5])
    later = sb[(sb["season"] == 2026) & (sb["faded"].isin(top5))]
    out["top5_2024_25"] = top5
    out["top5_in_2026"] = summarise(later, boot=False)
    # 2024 best five -> 2025
    s24 = sb[sb["season"] == 2024].groupby("faded")["profit_110"].agg(["mean", "size"])
    s24 = s24[s24["size"] >= 4].sort_values("mean", ascending=False)
    top24 = list(s24.index[:5])
    out["top5_2024"] = top24
    out["top5_2024_in_2025"] = summarise(sb[(sb["season"] == 2025) & sb["faded"].isin(top24)], boot=False)
    return out


# --------------------------------------------------------------------- report

def pct(x, d=1):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}%"


def sgn(x, d=1):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:+.{d}f}%"


def pv(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def main(argv):
    g = load(argv[1] if len(argv) > 1 else None)
    b = build_bets(g)

    results = {}
    tried = 0
    for (market, rule), grp in b.groupby(["market", "rule"], sort=False):
        results.setdefault(market, {})[rule] = {w: summarise(window(grp, w)) for w in WINDOWS}
        tried += 1

    par = {}
    for market, rule in [("spread", "favourites"), ("spread", "heavy public"),
                         ("total", "overs"), ("total", "night overs"),
                         ("moneyline", "favourites"), ("moneyline", "dogs +100 to +149")]:
        grp = window(b[(b["market"] == market) & (b["rule"] == rule)], MAIN)
        par[f"{market}: {rule}"] = {f"{k}-leg": parlays(grp, k) for k in (2, 3)}
    # the public's own parlay for contrast: every favourite on the moneyline
    pub = []
    for r in window(g.assign(season=g["season"]), MAIN).itertuples():
        if pd.isna(r.home_moneyline):
            continue
        fav = "home" if r.home_moneyline < r.away_moneyline else "away"
        pub.append(dict(season=r.season, week=r.week, outcome=su(r, fav),
                        odds=r.home_moneyline if fav == "home" else r.away_moneyline))
    pub = pd.DataFrame(pub)
    par["the public's parlay: moneyline favourites"] = {f"{k}-leg": parlays(pub, k) for k in (2, 3)}

    teams = team_table(g, b, MAIN)
    persist = team_persistence(g, b)
    n_team_tests = int(teams["fade_w"].add(teams["fade_l"]).gt(0).sum())
    sig_teams = teams[teams["fade_p_breakeven"] < 0.05]["team"].tolist()
    bonf = 0.05 / max(n_team_tests, 1)
    bonf_teams = teams[teams["fade_p_breakeven"] < bonf]["team"].tolist()

    out = dict(results=results, parlays=par, team_persistence=persist,
               team_tests=n_team_tests, team_sig_05=sig_teams, team_bonferroni=bonf_teams,
               straight_slices_tried=tried, popular_teams=sorted(POPULAR))
    (ROOT / "reports" / "fade_public.json").write_text(json.dumps(out, indent=1, default=float))
    teams.to_csv(ROOT / "reports" / "fade_public_teams.csv", index=False, float_format="%.4f")

    # ---- markdown tables for the write-up
    lines = []
    def table(market, rules):
        lines.append("| Fade rule | Bets | W-L-P | Win % | ROI at -110 | ROI at real price | 95% range (real) | p vs breakeven | 2014-23 win % | 2026 so far win % |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for rule in rules:
            r = results[market][rule]
            m, old, new = r[MAIN], r["2014-23"], r["2026 so far"]
            lo, hi = m.get("roi_real_95", (float("nan"), float("nan")))
            lines.append(f"| {rule} | {m['bets']} | {m['w']}-{m['l']}-{m['p']} | {pct(m['win'])} | "
                         f"{sgn(m['roi_110'])} | {sgn(m['roi_real'])} | {sgn(lo, 0)} to {sgn(hi, 0)} | "
                         f"{pv(m['p_breakeven'])} | {pct(old['win'])} ({old['bets']}) | {pct(new['win'])} ({new['bets']}) |")
        lines.append("")
    lines.append("### Spreads (bet against the public side)\n")
    table("spread", SPREAD_RULES)
    lines.append("### Totals (bet the under)\n")
    table("total", TOTAL_RULES)
    lines.append("### Moneylines (bet the public side's opponent to win outright)\n")
    lines.append("| Fade rule | Bets | W-L | Win % | Market said | ROI at real price | 95% range | 2014-23 ROI | 2026 so far ROI |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for rule in ML_RULES + [d[0] for d in DOG_PRICE]:
        r = results["moneyline"][rule]
        m, old, new = r[MAIN], r["2014-23"], r["2026 so far"]
        lo, hi = m.get("roi_real_95", (float("nan"), float("nan")))
        lines.append(f"| {rule} | {m['bets']} | {m['w']}-{m['l']} | {pct(m['win'])} | {pct(m.get('market_expected_win'))} | "
                     f"{sgn(m['roi_real'])} | {sgn(lo, 0)} to {sgn(hi, 0)} | {sgn(old['roi_real'])} | {sgn(new['roi_real'])} |")
    lines.append("")
    lines.append("### Parlays, 2024-25 (every combination of that week's fade bets)\n")
    lines.append("| Parlay of | Legs | Parlays | Hit % | ROI at real price | 95% range | ROI at -110 | Weeks in profit |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for k, v in par.items():
        for legs, s in v.items():
            if s:
                lo, hi = s["roi_real_95"]
                r110 = "-" if "moneyline" in k else sgn(s["roi_110"])  # -110 means nothing on moneylines
                lines.append(f"| {k} | {legs[0]} | {s['parlays']:,} | {pct(s['hit'])} | {sgn(s['roi_real'])} | "
                             f"{sgn(lo, 0)} to {sgn(hi, 0)} | {r110} | {pct(s['share_weeks_up'], 0)} |")
    lines.append("")
    lines.append("### Team by team, 2024-25: bet against each team every time it was favoured (spread)\n")
    lines.append("| Team | Games | Favoured | Won as favourite | Fade record (W-L-P) | Fade win % | ROI at -110 | p vs breakeven | Fade on moneyline (W-L, ROI) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in teams.itertuples():
        lines.append(f"| {r.team} | {r.games} | {r.favoured} | {r.won_as_fav} | {r.fade_w}-{r.fade_l}-{r.fade_p} | "
                     f"{pct(r.fade_win)} | {sgn(r.fade_roi_110)} | {pv(r.fade_p_breakeven)} | "
                     f"{r.fade_ml_w}-{r.fade_ml_l}, {sgn(r.fade_ml_roi)} |")
    lines.append("")
    (ROOT / "lab" / "cache").mkdir(parents=True, exist_ok=True)
    (ROOT / "lab" / "cache" / "fade_tables.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(json.dumps(dict(team_tests=n_team_tests, sig05=sig_teams, bonf=bonf_teams,
                          tried=tried, persist=persist), indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv)
