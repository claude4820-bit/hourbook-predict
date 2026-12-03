"""Run everything: python run.py [--games FILE] [--no-weather] [--no-markets] [--force]

1. Load the nflverse games file (downloads it unless --games is given).
2. Fetch weather for games not in data/weather.csv yet, and this season's injury
   reports (data/injuries.csv).
3. The first study (reports/BACKTEST.md): one model per bet type, variables
   picked on 2015-2022 and tested week by week from 2023. Rebuilt only when
   the variables or the weather data change; its picks feed the "Everything
   model" expert.
4. Save Kalshi and line prices for the next 8 days of games (log/markets.csv).
5. The brain (reports/REVIEW.md): replay every expert week by week, set each
   expert's trust, and score it all against the market. Rebuilt when there
   are new results or the experts or variables change.
6. The weather and injuries model, which calls over/under (method.json picks the
   way; "brain" goes back to the brain's blend). Replayed week by week from 2023
   into reports/totals_model.json.
7. Who starts at quarterback (a pre-game guess, log/starters.csv), then calls
   for the games in ask.txt: log/picks.csv, log/experts.csv, the
   journal, and public/nfl.json for Hourbook.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from hbpredict import (backtest, brain, data, experts, injuries, kalshi, picks, report, starters,  # noqa: E402
                       totals_model, variables as V, weather)


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default=data.GAMES_URL, help="path or URL of nflverse games.csv")
    ap.add_argument("--no-weather", action="store_true")
    ap.add_argument("--no-markets", action="store_true", help="skip the Kalshi price snapshot")
    ap.add_argument("--no-injuries", action="store_true", help="use saved injury reports only")
    ap.add_argument("--no-starters", action="store_true", help="skip the depth chart download")
    ap.add_argument("--force", action="store_true", help="rebuild the first study and the brain")
    ap.add_argument("--max-weather-calls", type=int, default=3000)
    ap.add_argument("--weather-minutes", type=float, default=12.0,
                    help="stop fetching weather after this long; the rest comes next run")
    a = ap.parse_args(argv)

    g = data.load(a.games)
    wpath = ROOT / "data" / "weather.csv"
    cache = weather.load_cache(wpath) if a.no_weather else weather.update(g, wpath, max_calls=a.max_weather_calls,
                                                                                    minutes=a.weather_minutes)
    g = weather.attach(g, cache)
    ipath = ROOT / "data" / "injuries.csv"
    raw = {}
    itab = injuries.load_cache(ipath) if a.no_injuries else injuries.update(ipath, int(g.season.max()), keep=raw)
    g = injuries.attach(g, itab)
    ctx = V.build_context(g)
    through = str(g[g.played].gameday.max())
    archive = int((cache.source == "archive").sum()) if len(cache) else 0

    # 3. The first study.
    bt_path = ROOT / "reports" / "backtest.json"
    old = read_json(bt_path).get("meta", {})
    if a.force or old.get("variables_version") != V.VERSION or old.get("weather_archive") != archive:
        summary, results = backtest.run(ctx)
        summary["meta"]["weather_archive"] = archive
        brain.save_json(bt_path, summary)
        (ROOT / "reports" / "BACKTEST.md").write_text(report.write(summary))
        preds = pd.concat(results.values(), ignore_index=True)
        preds["p"] = preds.p.round(4)
        preds.to_csv(ROOT / "reports" / "backtest_predictions.csv.gz", index=False)
        brain.save_json(ROOT / "model" / "selected.json", {
            "variables_version": V.VERSION, "data_through": through,
            "selected": {k: v["selected"] for k, v in summary["screens"].items()}})
        print(f"first study rebuilt through {through}")
    selected = read_json(ROOT / "model" / "selected.json").get("selected", {})

    # 4. Prices.
    now = picks.now_utc()
    kalshi_now = {} if a.no_markets else kalshi.snapshot(ctx, ROOT, now)
    mpath = ROOT / "log" / "markets.csv"
    markets = pd.read_csv(mpath) if mpath.exists() else None

    # 5. The brain.
    bpath = ROOT / "model" / "brain.json"
    state = read_json(bpath)
    sel_hash = hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()[:10]
    # Rebuild when results, experts, variables or the weather history change. While
    # weather history is still filling in, rebuild at most once per 100 new games.
    want = {"data_through": through, "experts_version": experts.VERSION,
            "variables_version": V.VERSION, "selected": sel_hash, "weather_archive": archive // 100}
    if a.force or any(state.get(k) != v for k, v in want.items()) or "weights" not in state:
        table = brain.replay(ctx, selected, markets)
        br, hist_w = brain.brain_replay(table)
        weights = brain.current_weights(table)
        sb = brain.scoreboard(br, hist_w, weights, ctx)
        props = brain.proposals(ctx, selected)
        sb["proposals"] = props
        brain.save_json(ROOT / "reports" / "scoreboard.json", sb)
        (ROOT / "reports" / "REVIEW.md").write_text(brain.review_md(sb, props))
        keep = ["game_id", "season", "week", "question", "y", "m"] + [c for c in br.columns if c.startswith("x_")] + ["brain", "confident"]
        out = br[keep].copy()
        for c in out.columns:
            if c.startswith("x_") or c in ("m", "brain"):
                out[c] = pd.to_numeric(out[c], errors="coerce").round(4)
        out.to_csv(ROOT / "reports" / "replay.csv.gz", index=False)
        hist_w.to_csv(ROOT / "reports" / "trust_history.csv", index=False)
        brain.save_json(bpath, {**want, "built": sb["meta"]["built"], "weights": weights,
                                "trusted": {q: [n for n, w in ws.items() if w >= brain.TRUSTED] for q, ws in weights.items()}})
        state = read_json(bpath)
        print(f"brain rebuilt through {through}")
    else:
        print(f"brain up to date through {through}")
    sb = read_json(ROOT / "reports" / "scoreboard.json") or None

    # 6. The weather and injuries model (over/under).
    how = totals_model.method(ROOT)
    tx = totals_model.frame(ctx)
    tr = totals_model.replay(ctx, tx)
    rp = ROOT / "reports" / "replay.csv.gz"
    rec = totals_model.summary(tr, pd.read_csv(rp) if rp.exists() else None)
    rec["method_in_use"] = how
    brain.save_json(ROOT / "reports" / "totals_model.json", rec)
    tr.assign(p=tr.p.round(4)).to_csv(ROOT / "reports" / "totals_replay.csv.gz", index=False)
    print(f"totals: {how}; model replay since {totals_model.SCORE_FROM}: {rec['vs_market']:+.3f} vs the line "
          f"over {rec['n']} games, confident {rec['confident']['won']}/{rec['confident']['n']}")

    # 7. Who starts at quarterback (a guess, for the trial over/under model), then the calls.
    season = int(g.season.max())
    sg = starters.guess(ctx, now, raw.get(season), None if a.no_starters else starters.depth_chart_qb1(season))
    slog = starters.record(ROOT / "log" / "starters.csv", sg, ctx, now)
    print(f"starters: {int(sg.new.sum()) if len(sg) else 0} new starters guessed in {len(sg)} team-games")
    picks.run(ctx, ROOT, selected, state.get("weights", {}), markets, kalshi_now, sb, now=now,
              totals={"method": how, "x": tx, "record": rec, "starters": starters.by_game(sg),
                      "starters_card": starters.scorecard(slog)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
