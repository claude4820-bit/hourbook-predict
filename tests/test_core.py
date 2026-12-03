"""Checks for the parts that must never go wrong: no peeking at results,
calls frozen at kickoff, honest scoring, and a file Hourbook can always read.

Run: python -m unittest discover -s tests
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hbpredict import brain as B, data, experts as E, injuries as I, kalshi, picks as P, ratings as R  # noqa: E402
from hbpredict import starters as S, totals_model as TM, variables as V, weather  # noqa: E402


def tiny_games(path: Path, n_weeks: int = 10, unplayed_last: bool = True) -> Path:
    """Four teams, two games a week, one season. The last week has no scores yet."""
    teams = ["KC", "LA", "BUF", "MIA"]
    rows = []
    rng = np.random.default_rng(1)
    for w in range(1, n_weeks + 1):
        day = (pd.Timestamp("2020-09-13") + pd.Timedelta(days=7 * (w - 1))).strftime("%Y-%m-%d")
        pairs = [(teams[0], teams[1]), (teams[2], teams[3])] if w % 2 else [(teams[0], teams[2]), (teams[1], teams[3])]
        for a, h in pairs:
            played = not (unplayed_last and w == n_weeks)
            hs, as_ = (int(rng.integers(10, 35)), int(rng.integers(10, 35))) if played else (None, None)
            rows.append({
                "game_id": f"2020_{w:02d}_{a}_{h}", "season": 2020, "game_type": "REG", "week": w,
                "gameday": day, "gametime": "13:00", "away_team": a, "away_score": as_, "home_team": h,
                "home_score": hs, "location": "Home", "espn": 400000000 + len(rows), "away_rest": 7,
                "home_rest": 7, "away_moneyline": 120, "home_moneyline": -140, "spread_line": 2.5,
                "total_line": 45.5, "div_game": 0, "roof": "outdoors", "surface": "grass", "temp": 60,
                "wind": 5, "away_qb_id": f"qb-{a}", "home_qb_id": f"qb-{h}", "away_coach": f"c-{a}",
                "home_coach": f"c-{h}", "referee": "Ref One", "stadium_id": "ATL00",
            })
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def tiny_ctx(tmp: Path):
    g = data.load(str(tiny_games(tmp / "games.csv")))
    g = weather.attach(g, weather.load_cache(tmp / "none.csv"))
    return V.build_context(g)


class AskFile(unittest.TestCase):
    def test_reads_games_aliases_week_and_bad_lines(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ask.txt"
            p.write_text("# comment\nKC @ LAR  # Thursday\nbuf at mia\nweek\nnonsense line\n")
            games, week, bad = P.read_ask(p)
        self.assertEqual(games, [("KC", "LA"), ("BUF", "MIA")])
        self.assertTrue(week)
        self.assertEqual(bad, ["nonsense line"])


class Kickoff(unittest.TestCase):
    def test_eastern_to_utc_across_daylight_saving(self):
        self.assertEqual(str(data.kickoff_utc("2026-12-03", "20:15")), "2026-12-04 01:15:00+00:00")
        self.assertEqual(str(data.kickoff_utc("2026-09-13", "13:00")), "2026-09-13 17:00:00+00:00")


class NoPeeking(unittest.TestCase):
    def test_form_uses_only_earlier_games(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = tiny_ctx(Path(d))
        # KC's first game: no earlier games, so no form yet.
        first = ctx[(ctx.home == "KC") | (ctx.away == "KC")].iloc[0]
        side = "home" if first.home == "KC" else "away"
        self.assertTrue(np.isnan(first[f"{side}_margin3"]))
        # KC's second game: form equals the first game's margin exactly.
        second = ctx[(ctx.home == "KC") | (ctx.away == "KC")].iloc[1]
        m1 = first.margin if side == "home" else -first.margin
        side2 = "home" if second.home == "KC" else "away"
        self.assertAlmostEqual(second[f"{side2}_margin3"], m1)


def call(gid, kickoff, q="moneyline", p=0.6, expert=None):
    r = {"game_id": gid, "kickoff": kickoff, "question": q, "p": p}
    if expert:
        r.update(expert=expert, status="live", nudge=0.1, weight=0.5, why="x")
    return r


class Freezing(unittest.TestCase):
    def test_calls_freeze_at_kickoff_and_dropped_games_leave(self):
        cols = ["game_id", "kickoff", "question", "p", "first_made_at", "first_p", "made_at"]
        t0 = pd.Timestamp("2026-12-03T00:00:00Z")
        ko = "2026-12-04T01:15:00Z"
        log = P.upsert(pd.DataFrame(columns=cols), [call("g1", ko, p=0.55), call("g2", ko, p=0.4)],
                       ["game_id", "question"], {"g1", "g2"}, t0, cols)
        self.assertEqual(len(log), 2)
        # Later, before kickoff: g1 is updated, g2 was taken off the list.
        t1 = t0 + pd.Timedelta(hours=5)
        log = P.upsert(log, [call("g1", ko, p=0.6)], ["game_id", "question"], {"g1"}, t1, cols)
        self.assertEqual(list(log.game_id), ["g1"])
        self.assertEqual(float(log.p[0]), 0.6)
        self.assertEqual(float(log.first_p[0]), 0.55)
        # After kickoff: new calls are ignored and the row stays as it was.
        t2 = pd.Timestamp(ko) + pd.Timedelta(minutes=1)
        log2 = P.upsert(log, [call("g1", ko, p=0.9)], ["game_id", "question"], set(), t2, cols)
        self.assertEqual(float(log2.p[0]), 0.6)
        self.assertEqual(log2.made_at[0], P.iso(t1))

    def test_quiet_expert_drops_out_before_kickoff(self):
        cols = P.EXPERT_COLS
        t0 = pd.Timestamp("2026-12-03T00:00:00Z")
        ko = "2026-12-04T01:15:00Z"
        log = P.upsert(pd.DataFrame(columns=cols), [call("g1", ko, expert="form"), call("g1", ko, expert="weather")],
                       ["game_id", "question", "expert"], {"g1"}, t0, cols)
        log = P.upsert(log, [call("g1", ko, expert="form")], ["game_id", "question", "expert"], {"g1"},
                       t0 + pd.Timedelta(hours=1), cols)
        self.assertEqual(list(log.expert), ["form"])


class Scoring(unittest.TestCase):
    def test_outcomes_and_pushes(self):
        g = pd.Series({"margin": 3.0, "points": 45.0})
        self.assertEqual(P.outcome(g, "moneyline", None), 1.0)
        self.assertEqual(P.outcome(g, "spread", 3.0), "push")      # home won by exactly the spread
        self.assertEqual(P.outcome(g, "spread", 2.5), 1.0)         # home covered
        self.assertEqual(P.outcome(g, "spread", -1.5), 1.0)
        self.assertEqual(P.outcome(g, "spread", 6.5), 0.0)
        self.assertEqual(P.outcome(g, "totals", 45.0), "push")
        self.assertEqual(P.outcome(g, "totals", 47.5), 0.0)

    def test_pick_text(self):
        self.assertEqual(P.pick_text("spread", 0.6, "LA", "KC", -1.5), "LA +1.5")
        self.assertEqual(P.pick_text("spread", 0.4, "LA", "KC", -1.5), "KC -1.5")
        self.assertEqual(P.pick_text("totals", 0.4, "LA", "KC", 42.5), "under 42.5")


class ClosingLine(unittest.TestCase):
    def test_moves_toward_and_against_the_first_call(self):
        # Over at 42.5, closes 44: the market moved our way by 1.5 points.
        self.assertEqual(P.clv("totals", 0.55, 42.5, 0.5, 44.0, 0.5), 1.5)
        self.assertEqual(P.clv("totals", 0.45, 42.5, 0.5, 44.0, 0.5), -1.5)
        # Home +1.5 (line -1.5) closes home +3 (line -3): worse for a home call, better for an away call.
        self.assertEqual(P.clv("spread", 0.6, -1.5, 0.5, -3.0, 0.5), -1.5)
        self.assertEqual(P.clv("spread", 0.4, -1.5, 0.5, -3.0, 0.5), 1.5)
        # Who wins: we liked the home team more than the market's 47%; it closed at 52%.
        self.assertEqual(P.clv("moneyline", 0.52, -1.5, 0.47, -1.5, 0.52), 5.0)
        self.assertIsNone(P.clv("totals", 0.55, None, 0.5, 44.0, 0.5))

    def test_first_line_is_kept_and_backfilled_and_scored(self):
        with tempfile.TemporaryDirectory() as t:
            ctx = tiny_ctx(Path(t))
            g = ctx[ctx.played].iloc[-1]
            ko = pd.Timestamp(g.kickoff)
            row = {"game_id": g.game_id, "kickoff": P.iso(ko), "question": "totals", "line": 44.0,
                   "market_p": 0.5, "p": 0.56, "pick": "over 44"}
            log = P.upsert(P.load(Path(t) / "none.csv", P.PICK_COLS), [row], ["game_id", "question"],
                           {g.game_id}, ko - pd.Timedelta(days=2), P.PICK_COLS)
            self.assertEqual(float(log.first_line.iloc[0]), 44.0)
            log = P.upsert(log, [{**row, "line": 45.0}], ["game_id", "question"], {g.game_id},
                           ko - pd.Timedelta(days=1), P.PICK_COLS)
            self.assertEqual(float(log.first_line.iloc[0]), 44.0)   # the first line stays
            self.assertEqual(float(log.line.iloc[0]), 45.0)
            old = log.assign(first_line=np.nan)
            mk = pd.DataFrame({"at": [P.iso(ko - pd.Timedelta(days=3)), P.iso(ko - pd.Timedelta(hours=1))],
                               "game_id": g.game_id, "spread_line": 2.5, "total_line": [43.5, 47.0],
                               "line_home": 0.55})
            self.assertEqual(float(P.fill_first(old, mk).first_line.iloc[0]), 43.5)  # snapshot before the call
            picks, _ = P.score(log, P.load(Path(t) / "none2.csv", P.EXPERT_COLS), ctx, ko + pd.Timedelta(days=1))
            r = picks.iloc[0]
            self.assertEqual(float(r.close_line), float(g.total_line))
            self.assertAlmostEqual(float(r.clv), float(g.total_line) - 44.0)
            self.assertIn("Closing line:", P.clv_note(r))
            card = P.scorecard(picks, P.load(Path(t) / "none2.csv", P.EXPERT_COLS))
            self.assertEqual(card["questions"]["totals"]["closing_line"]["n"], 1)
            md = P.live_md(card, ko + pd.Timedelta(days=1))
            self.assertIn("Closing line: moved toward our first call", md)


class Trust(unittest.TestCase):
    def test_no_evidence_means_no_trust(self):
        D, spoke = np.zeros((10, 3)), np.zeros((10, 3), bool)
        w = B.fit_weights(D, spoke, np.ones(10), np.zeros(10), np.ones(3, bool))
        self.assertTrue((w == 0).all())

    def test_good_expert_earns_trust_and_noise_does_not(self):
        rng = np.random.default_rng(0)
        n = 6000
        truth = rng.normal(0, 0.6, n)          # what the market misses
        m = rng.normal(0, 1, n)                # market log-odds
        y = (rng.random(n) < B.sig(m + truth)).astype(float)
        D = np.column_stack([truth + rng.normal(0, 0.2, n), rng.normal(0, 0.6, n)])
        spoke = np.ones_like(D, bool)
        w = B.fit_weights(D, spoke, y, m, np.ones(2, bool))
        self.assertGreater(w[0], 0.5)
        self.assertEqual(w[1], 0.0)
        # A trial expert gets no say, however good.
        w2 = B.fit_weights(D, spoke, y, m, np.array([False, True]))
        self.assertEqual(w2[0], 0.0)

    def test_confident_needs_two_trusted_experts_agreeing(self):
        names = ["a", "b", "c"]
        m = np.array([0.0])
        w = np.array([0.8, 0.8, 0.0])
        spoke = np.ones((1, 3), bool)
        _, conf, _, _ = B.combine(m, np.array([[0.2, 0.2, 0.0]]), spoke, w, "moneyline", names)
        self.assertTrue(conf[0])
        _, conf, _, _ = B.combine(m, np.array([[0.4, -0.06, 0.0]]), spoke, w, "moneyline", names)
        self.assertFalse(conf[0])  # one trusted expert disagrees
        _, conf, _, _ = B.combine(m, np.array([[0.02, 0.02, 0.0]]), spoke, w, "moneyline", names)
        self.assertFalse(conf[0])  # too close to the market


class Markets(unittest.TestCase):
    def test_kalshi_tickers_and_overround(self):
        ms = [{"ticker": "KXNFLGAME-26DEC03KCLA-KC", "event_ticker": "KXNFLGAME-26DEC03KCLA",
               "yes_bid_dollars": "0.53", "yes_ask_dollars": "0.55", "volume_fp": "100"},
              {"ticker": "KXNFLGAME-26DEC03KCLA-LA", "event_ticker": "KXNFLGAME-26DEC03KCLA",
               "yes_bid_dollars": "0.46", "yes_ask_dollars": "0.48", "volume_fp": "50"}]
        t = kalshi.by_game(ms)
        e = t[("2026-12-03", frozenset({"KC", "LA"}))]
        self.assertAlmostEqual(kalshi.home_chance(e, "LA", "KC"), 0.47 / (0.47 + 0.54), places=6)

    def test_forward_calls_ignore_prices_after_kickoff(self):
        ko = pd.Timestamp("2026-12-04T01:15:00Z")
        mk = pd.DataFrame({"at": ["2026-12-01T00:00:00Z", "2026-12-03T00:00:00Z", "2026-12-04T02:00:00Z"],
                           "game_id": ["g"] * 3, "kalshi_home": [0.4, 0.45, 0.9],
                           "line_home": [0.40, 0.46, 0.95]})
        fc = E.forward_calls(mk, ["g"], pd.Series({"g": 0.0}), before={"g": ko})
        self.assertAlmostEqual(fc["kalshi"]["g"][0], 0.45)
        self.assertIn("g", fc["line_move"])  # 40% -> 46% over two days


class PublicFile(unittest.TestCase):
    def test_json_is_strict(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            B.save_json(p, {"a": float("nan"), "b": [np.float64(1.5), np.int64(2)], "c": np.bool_(True)})
            self.assertEqual(json.loads(p.read_text()), {"a": None, "b": [1.5, 2], "c": True})


class ScoringRatings(unittest.TestCase):
    def test_ratings_use_only_earlier_games(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = tiny_ctx(Path(d))
        R.MIN_GAMES, old = 4, R.MIN_GAMES
        try:
            a = R.expected_total(ctx, 120, from_season=2020)
            later = ctx.week >= 6
            ctx2 = ctx.copy()
            ctx2.loc[later & ctx2.played, "home_score"] += 30
            b = R.expected_total(ctx2, 120, from_season=2020)
        finally:
            R.MIN_GAMES = old
        early = ctx.week <= 6
        self.assertTrue(np.allclose(a[early].dropna(), b[early].dropna()))
        self.assertGreater(b[ctx.week == 9].mean(), a[ctx.week == 9].mean())


class Injuries(unittest.TestCase):
    def test_share_out_uses_earlier_games_only(self):
        snaps = pd.DataFrame({"season": 2020, "week": [1, 2, 3, 3], "team": "KC",
                              "player": ["Ann Lee", "Ann Lee", "Ann Lee", "Bo Q"],
                              "offense_pct": [0.8, 0.6, 1.0, 1.0], "defense_pct": 0.0,
                              "position": ["WR", "WR", "WR", "QB"]})
        inj = pd.DataFrame({"season": 2020, "week": [3, 4, 4], "team": "KC",
                            "full_name": ["Ann Lee Jr.", "Ann Lee", "Bo Q"],
                            "report_status": ["Doubtful", "Out", "Out"], "position": ["WR", "WR", "QB"]})
        tw = I.team_weeks(inj, snaps).set_index(["season", "week", "team"])
        self.assertAlmostEqual(tw.loc[(2020, 3, "KC"), "off_out"], 0.75 * 0.7)  # weeks 1-2 only
        self.assertAlmostEqual(tw.loc[(2020, 4, "KC"), "off_out"], 0.8)
        self.assertEqual(tw.loc[(2020, 4, "KC"), "qb_out"], 1.0)
        g = pd.DataFrame({"season": [2020, 2020, 2011], "week": [4, 5, 4], "home": ["KC", "KC", "KC"],
                          "away": ["LA", "LA", "LA"]})
        a = I.attach(g, tw.reset_index())
        self.assertAlmostEqual(a.inj_sum_off[0], 0.8 + 3.0)
        self.assertEqual(a.inj_sum_off[1], 0.0)          # nobody listed counts as 0
        self.assertTrue(np.isnan(a.inj_sum_off[2]))       # before injury data begins
        self.assertEqual(list(a.inj_known), [True, False, False])


class TotalsMethod(unittest.TestCase):
    def test_switch_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(TM.method(root), TM.NAME)
            (root / "method.json").write_text('{"totals": "brain"}')
            self.assertEqual(TM.method(root), "brain")
            (root / "method.json").write_text('{"totals": "magic"}')
            self.assertEqual(TM.method(root), TM.NAME)

    def test_model_learns_wind_and_says_why(self):
        rng = np.random.default_rng(3)
        n = 3000
        x = pd.DataFrame({c: rng.normal(size=n) for c in TM.FEATURES})
        x["wind_mph"] = rng.uniform(0, 25, n)
        x["y"] = (rng.random(n) < 1 / (1 + np.exp(0.08 * (x.wind_mph - 12)))).astype(float)
        x["usable"] = True
        x["key"] = 202001
        mdl = TM.fit(x, x.usable)
        calm, gale = x.iloc[[0]].assign(wind_mph=0.0), x.iloc[[0]].assign(wind_mph=25.0)
        self.assertGreater(mdl.predict(calm)[0], mdl.predict(gale)[0])
        self.assertIn("wind 25 mph \u2192 under", TM.why(mdl, gale.assign(dome=0.0, temp_f=50.0)))

    def test_model_makes_the_totals_call_and_brain_stays_on_record(self):
        ctx = pd.DataFrame({"game_id": ["g1"]}, index=[7])
        calls = [{"i": 7, "question": "totals", "market": 0.5, "p": 0.52, "confident": False, "agree": "", "oppose": "",
                  "calls": [{"expert": "weather", "p": 0.53}]},
                 {"i": 7, "question": "moneyline", "market": 0.6, "p": 0.62, "confident": False, "agree": "", "oppose": "",
                  "calls": []}]
        out = P.apply_totals(calls, {"g1": {"p": 0.41, "confident": True, "why": "Wind (mph) 22 \u2192 under"}}, ctx)
        t = out[0]
        self.assertEqual((t["p"], t["confident"], t["agree"]), (0.41, True, TM.NAME))
        self.assertEqual([c["expert"] for c in t["calls"][:2]], [TM.NAME, "brain"])
        self.assertEqual(t["calls"][1]["p"], 0.52)
        self.assertIs(out[1], calls[1])


class Starters(unittest.TestCase):
    def test_guess_from_report_and_depth_chart(self):
        with tempfile.TemporaryDirectory() as t:
            ctx = tiny_ctx(Path(t))
            now = ctx[~ctx.played].kickoff.min() - pd.Timedelta(days=1)
            wk = int(ctx[~ctx.played].week.iloc[0])
            report = pd.DataFrame({"season": [2020], "week": [wk], "team": ["KC"], "gsis_id": ["qb-KC"],
                                   "report_status": ["Out"]})
            dc = pd.DataFrame({"team": ["BUF", "MIA"], "gsis_id": ["qb-BUF", "backup-MIA"], "name": ["A", "B"],
                               "dt": [now, now]})
            g = S.guess(ctx, now, report, dc).set_index("team")
            self.assertEqual(int(g.loc["KC", "new"]), 1)     # last starter listed Out
            self.assertEqual(int(g.loc["MIA", "new"]), 1)    # depth chart has someone else first
            self.assertEqual(int(g.loc["BUF", "new"]), 0)    # same man as last game
            self.assertIn("listed Out", g.loc["KC", "why"])
            path = Path(t) / "starters.csv"
            log = S.record(path, g.reset_index(), ctx, now)
            self.assertEqual(len(log), 4)
            later = ctx[~ctx.played].kickoff.min() + pd.Timedelta(hours=1)
            log = S.record(path, g.reset_index().assign(new=0), ctx, later)  # after kickoff: frozen
            self.assertEqual(int(log.set_index("team").loc["KC", "new"]), 1)
            self.assertEqual(S.scorecard(log)["checked"], 0)  # not played yet

    def test_trial_model_is_logged_without_a_say(self):
        with tempfile.TemporaryDirectory() as t:
            ctx = tiny_ctx(Path(t))
            idx = ctx.index[~ctx.played]
            x = TM.frame(ctx)
            x.loc[x.usable, "qb_new_any"] = np.tile([0.0, 1.0], int(x.usable.sum()) // 2 + 1)[: int(x.usable.sum())]
            big = pd.concat([x[x.usable]] * 30 + [x[~x.usable]])  # enough rows to fit
            ctx2 = ctx.loc[big.index].reset_index(drop=True)
            big = big.reset_index(drop=True)
            idx2 = ctx2.index[~ctx2.played]
            g = {ctx2.game_id[i]: {"home": {"team": ctx2.home[i], "new": 1, "why": "x"},
                                   "away": {"team": ctx2.away[i], "new": 0, "why": "y"}} for i in idx2}
            tr = TM.live_trial(ctx2, idx2, big, g)
            self.assertTrue(tr)
            self.assertTrue(all(v["why"].startswith("Starting QBs:") for v in tr.values()))
            calls = [{"i": idx2[0], "question": "totals", "p": 0.5, "calls": [], "confident": False,
                      "agree": "", "oppose": ""}]
            out = P.apply_totals(calls, {ctx2.game_id[idx2[0]]: {"p": 0.55, "confident": True, "why": "w"}}, ctx2, tr)
            names = [c["expert"] for c in out[0]["calls"]]
            self.assertEqual(names, [TM.NAME, TM.TRIAL, "brain"])
            self.assertEqual(out[0]["p"], 0.55)               # the trial has no say in the pick
            self.assertEqual(out[0]["calls"][1]["weight"], 0.0)


class EndToEnd(unittest.TestCase):
    def test_run_on_tiny_season(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ctx = tiny_ctx(root)
            (root / "ask.txt").write_text("KC @ BUF\nMIA vs LA\nNYJ @ NE\n")
            now = ctx[~ctx.played].kickoff.min() - pd.Timedelta(days=1)
            pub = P.run(ctx, root, {}, {}, None, {}, None, now=now, log=lambda *a: None)
            json.loads((root / "public" / "nfl.json").read_text())
            self.assertEqual(pub["not_found"], ["NYJ @ NE"])
            self.assertTrue(all("moneyline" in g for g in pub["games"]))
            self.assertTrue((root / "log" / "picks.csv").exists())
            self.assertTrue(any(root.glob("journal/2020/week-*/*.md")))
            live = (root / "reports" / "LIVE.md").read_text()
            self.assertIn("No asked game has been played yet.", live)
            self.assertIn("## Calls waiting for a result", live)
            self.assertEqual(sum(1 for x in live.splitlines() if x.startswith("| ") and " at " in x), len(pub["games"]))


if __name__ == "__main__":
    unittest.main()
