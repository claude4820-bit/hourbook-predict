# hourbook-predict

Football win chances for [Hourbook](https://github.com/claude4820-bit/hourbook), built as a study: every
idea is an **expert** that makes its own call on every game, every call is saved before kickoff, and
a **brain** trusts the experts that keep beating the betting market. Nothing here bets, trades or
spends money. It runs free on GitHub Actions and publishes one small file that Hourbook reads.

## What to look at

| File | What it is |
|---|---|
| `ask.txt` | The games to call, one per line (`KC @ LA`), or `week` for the next 7 days. |
| `method.json` | How over/under is called: `weather_injuries` (default) or `brain` (the old way). |
| `reports/METHODS.md` | The overnight bake-off: every method and data source replayed against the closing line, and what won. |
| `reports/FINDINGS.md` | A one-page, plain-English summary of what was tested, what works and what the live record will show. |
| `reports/FADE_PUBLIC.md` | Betting against the public: two NFL seasons of fading favourites, popular teams, overs and parlays, team by team, with the margin and chance checks. |
| `reports/totals_model.json` | The weather and injuries model's replay record since 2023, against the line and the brain. |
| `journal/<season>/week-NN/AWAY-at-HOME.md` | One page per asked game: every expert's call and reason, the brain's pick, and the result. |
| `reports/REVIEW.md` | The weekly review: each expert's scoreboard against the market, its trust now and 8 weeks ago, and proposed new experts. |
| `reports/LIVE.md` | The live record: calls made before kickoff, scored after, with closing-line moves, the over/under trial and how the starting-QB guess did. |
| `log/picks.csv` | The calls for asked games: first and last call, both from before kickoff, then the result, and how far the line moved toward the first call by kickoff (closing-line value, `clv`). |
| `log/experts.csv` | Every expert's call for asked games, scored the same way. |
| `log/starters.csv` | Who we guess starts at quarterback for each team in the next 8 days, frozen at kickoff and checked after the game. |
| `log/markets.csv` | Kalshi and sportsbook prices for the next 8 days of games, saved as they move. |
| `reports/BACKTEST.md` | The first study: one model per bet type, variables chosen on 2015-2022, tested week by week from 2023. |
| `public/nfl.json` | The file Hourbook reads. |

## How it works

1. **Variables** (`hbpredict/variables.py`): 64 measurable things about a game, from data that was
   known before kickoff: ratings, recent form, head to head, rest, travel, weather, referee,
   quarterbacks and coaches, betting lines.
2. **Experts** (`hbpredict/experts.py`): each idea is one expert built from a few variables. It starts
   from the market's chance and says how far its idea moves it. It stays quiet when its idea doesn't
   apply (the weather expert on a calm day), and isn't scored then. Two experts (Kalshi price and
   line movement) use data collected from now on, so they start with no record.
3. **Brain** (`hbpredict/brain.py`): adds up the experts' nudges, each times its trust. Trust is learned
   from how much each expert's past calls beat the market, measured by log loss (how good the chances
   were, not just whether the pick won). Only experts with a winning record get any trust, and an
   expert needs about 1,000 games of evidence to earn even half of what its record suggests, so a lucky
   week can't swing it. A pick is **confident** only when the brain is at least 3 points off the market
   and two trusted experts agree with none pushing the other way. The brain calls who wins and the
   spread.
4. **Over/under** (`hbpredict/totals_model.py`): called by the weather and injuries model, which beat
   both the line and the brain in the overnight bake-off (`reports/METHODS.md`). It starts at the line
   and nudges from wind, cold, injuries (`hbpredict/injuries.py`) and opponent-adjusted scoring ratings
   (`hbpredict/ratings.py`). The brain's own totals call is still logged as the expert "brain", so the
   old way keeps a record. To go back, set `"totals": "brain"` in `method.json`.
   A trial version that also knows the likely starting quarterback (`hbpredict/starters.py`: last
   game's starter on the injury report, or someone else first on the depth chart) is logged next to
   it with no say, so it builds a live record before anyone trusts it.
5. **Honest replay**: experts are replayed week by week from 2021 and the brain from 2023, each week
   using only games played before it, so the review shows what it would really have done.
6. **Every run** (about hourly once the repo is public, every 2 hours before that): fetch new results,
   weather and prices, rebuild the replay and review when there are new results, update calls for
   asked games until kickoff, then freeze and score them.

## Adding an idea

Add an `Expert(...)` to `hbpredict/experts.py` with `status="trial"`. If it needs a new variable, add it
to `hbpredict/variables.py` first. A trial expert makes calls and gets scored but has no say until it's
switched to `"live"` after the review shows it beating the market. Ideas waiting on a data source
(injuries, pundits) are listed at the bottom of the review.

## Data, all free

- Games, scores, lines, quarterbacks, referees: [nflverse](https://github.com/nflverse/nfldata).
- Weather: [Open-Meteo](https://open-meteo.com/) (free for non-commercial use). Each run fetches for up to 12 minutes, newest games first, so years of history fill in over the first few runs.
- Kalshi prices: Kalshi's public market data (read only, no account).
- Injury reports and playing time: [nflverse-data](https://github.com/nflverse/nflverse-data) releases
  (`injuries`, `snap_counts`), from 2012. Past seasons are worked out once into `data/injuries.csv`;
  the current season is refreshed every run.
- Depth charts: [nflverse-data](https://github.com/nflverse/nflverse-data) releases (`depth_charts`), read
  from the newest daily snapshot each run (only the first rows of the file are downloaded).
- The bake-off in `lab/` also used nflverse play-by-play (2006 on). It isn't needed for the live picks.

## Running it yourself

```
pip install -r requirements.txt
python -m unittest discover -s tests
python run.py            # --no-weather and --no-markets skip the network calls
```
