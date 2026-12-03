# The overnight bake-off (Dec 3, 2026)

Which method, and which free data, call football games better than the closing betting line?
Every method was replayed honestly: each season (or each week) was called by a model fit only on
games played before it, using only what was known before kickoff. The code is in `lab/`.

**The answer, short:** the closing line is very hard to beat. Only over/under showed a small edge
that held up against chance, from weather, injuries and scoring ratings. That model now calls
over/under (`hbpredict/totals_model.py`). For who wins, nothing beat the current brain, and for
the spread nothing beat the line, so both stay as they were.

## How it's scored

- **Gain vs the line**: how much lower the method's log loss is than the closing line's, per game,
  times 100. Log loss judges the chances themselves, not just whether a pick won. +0.10 is a small
  edge; the line itself scores 0. For the spread and totals the line is a coin flip (50%).
- **Windows**: 2014-2022 was used to choose settings; 2023 to now (the same seasons the brain is
  scored on) was judged once at the end. A result counts only if it holds in both.
- **Seasons up**: in how many seasons the method beat the line. Steady beats lucky.
- **±** is one standard error. A gain smaller than about twice its ± could be luck.

## 1. Methods (who wins, 2014-2022 / 2023 on)

| Method | Gain 2014-22 | Gain 2023 on |
|---|---:|---:|
| Line plus recent form and margin ratings, heavily shrunk | +0.04 ± 0.06 (6 of 9 seasons) | +0.13 ± 0.10 (3 of 4) |
| Line plus recent form only | +0.03 | +0.12 |
| Current brain (experts weighed by trust; own experts only before 2023) | -0.06 ± 0.03 (1 of 8) | +0.14 ± 0.12 (with the Everything model) |
| Everything in one model | -0.53 | -0.54 |
| Boosted trees, line as one input | -0.91 | -1.49 |
| Ratings alone, ignoring the line | -1.9 to -3.0 | |

Game for game since 2023, the best new method and the current brain are level (-0.01 ± 0.09), so
the brain stays. Big models and trees lose to the line: they chase noise. Anything that ignores
the line loses badly.

**Spread:** every method that looked good in 2014-2022 lost to the line in 2023 on (at most 1 of 4
seasons up). No edge.

## 2. Over/under

| Method | Gain 2014-22 | Gain 2023 on |
|---|---:|---:|
| Weather + injuries + scoring ratings (refit weekly, as it runs live) | +0.10 ± 0.08 (5-6 of 9) | +0.15 ± 0.13 (3 of 4) |
| Weather + injuries | +0.06 | +0.19 |
| Current brain's blend of experts | -0.03 ± 0.10 | +0.02 (live brain) |

**Does it hold up against chance?** Resampling whole weeks 20,000 times:

- Against the line, 2015 to now (3,179 games): **+0.14**, chance it's really no better: about 2%
  (2014 to now, 3,443 games: +0.11, about 5%). The brain's blend over the same games: -0.01 (no edge).
- Against the brain head to head, same games: +0.15, chance it's really no better: about 6%;
  better in 7 of 12 seasons.
- Confident calls (3 points or more from 50%), 2014 to now: **200 of 365 won (54.8%)**. Better
  than a coin flip (chance of luck about 4%), but not yet clearly above the 52.4% a bettor needs at
  standard -110 prices (chance of luck about 19%).
- Since 2023, same games: the new model's confident calls won 75 of 137 (54.7%); the brain's, at
  the same 3-point edge, 52 of 98 (53.1%).

**Is the weather honest?** The replay's newer seasons use observed weather over the whole game,
which the line couldn't know. Re-scored with only the kickoff temperature and wind from the
gamebook (known as the line closes), the edge is the same or better: +0.10 (2014-22) and +0.16
(2023 on). Rain was never used. Live, the model uses Open-Meteo's forecast.

So it ships, as a small but real edge, with the brain's totals call kept on record beside it.

## 3. Which data adds signal

Each free source added to (or removed from) the best model, one at a time. Positive helps.

**Who wins** (base: line + recent form + margin ratings)

| Change | 2014-22 | 2023 on |
|---|---:|---:|
| Remove recent form | -0.02 | -0.09 |
| Remove margin ratings | -0.01 | -0.01 |
| Add record against the line | +0.04 ± 0.04 | +0.02 |
| Add injuries | -0.03 | +0.03 |
| Add travel | -0.03 | +0.07 |
| Add rest and schedule | -0.07 | +0.03 |
| Add play-by-play efficiency (EPA, success rate) | -0.01 to 0.00 | -0.03 to 0.00 |
| Add weather | -0.08 | -0.04 |
| Add venue, referee, quarterback, coach | -0.02 to -0.06 | -0.01 to -0.15 |

Recent form is the one source that matters. Play-by-play efficiency, which many models lean on,
added nothing beyond the line: the line already knows it.

**Over/under** (base: weather + injuries + scoring ratings)

| Change | 2014-22 | 2023 on |
|---|---:|---:|
| Remove weather | -0.09 | -0.07 |
| Remove injuries | +0.01 | -0.13 |
| Remove scoring ratings | -0.04 | +0.03 |
| Add a new starting QB | **+0.07 ± 0.04 (7 of 9)** | **+0.12 ± 0.08** |
| Add grass vs turf | +0.02 (7 of 9) | +0.02 |
| Add pace, play-by-play, recent scoring, over/under record, rest, travel, referee, head to head | -0.07 to 0.00 | -0.07 to 0.00 |

A new starting quarterback helps totals in both windows, but the free schedule file only names a
starter after the game, so it can't be used live yet (see next steps). Grass is too small to trust.

**Spread:** nothing helps in 2023 on.

**Not tested:** opening lines and line movement over past seasons. No free source was reachable
from the build machine. The study already saves line moves going forward (`log/markets.csv`).

## 4. What changed

- Over/under is called by the weather and injuries model. `method.json` switches it back to the
  brain (`"totals": "brain"`).
- The brain's totals call is still made and logged as the expert "brain", so the old way keeps a
  live record next to the new one.
- New free data in the live run: injury reports and playing time (`hbpredict/injuries.py`), and
  opponent-adjusted scoring ratings (`hbpredict/ratings.py`).
- Who wins and the spread are unchanged.

## 5. Next

- A pre-game source for the starting quarterback (the biggest untapped signal for totals).
- Check that the win chances are calibrated (a 60% call wins about 60% of the time).
- Track closing-line value for future picks: whether our early calls move the way the line later
  does, which shows skill much faster than wins and losses.
- Keep testing new ideas one at a time with the same replay.

## 6. Second round (Dec 3, early morning)

Same honest replay, same chance checks. Nothing here changes who wins or the spread.

**Calibration.** When the closing line says 60%, the favourite wins about 60% of the time: every
band from 20% to 80% is within 2.5 points (5,061 games since 2008). The brain is the same within
noise. Stretching or squeezing the chances, fit on earlier seasons only, gained +0.02 (2014-2022)
and +0.04 (2023 on), both well inside the noise. Nothing to fix.

**A pre-game starting quarterback.** The closing line already knows who starts, because the
inactive list comes out 90 minutes before kickoff. Before that, a guess from the free nflverse
depth chart (the QB listed first 3 hours before kickoff) and the injury report (last week's
starter listed Out or Doubtful) caught 106 of the 121 starter changes in 2025-26, and 106 of its
124 flags were right (85%).

The pattern is mostly at home: when the home team starts a new quarterback the game went over
43% of the time (593 games since 2008), against 50% with no new starter. Ten of the last 13
seasons lean that way. Adding the two quarterback variables (new starters in the game, and away
minus home) to the over/under model, refit every week:

| | 2014-2022 | 2023 on | 2014 on |
|---|---:|---:|---:|
| Real starter | +0.08 (p 0.02) | +0.11 (p 0.07) | +0.09 (p 0.008, 9 of 13 seasons) |
| Guess, with its error rate added at random | +0.06 (p 0.05) | +0.15 (p 0.02) | +0.08 (p 0.005) |
| The actual guess, 2025-26 only (464 games) | | | +0.00 (real starter on the same games +0.09) |

It is the strongest idea left, but the one direct test of the real guess shows nothing yet, so it
is not the default. (A version with only "new starters in the game" added about half as much.)

**Kickoff-time weather.** The published replay used weather measured during the game (the
strongest wind over the three hours of play) for recent games. Scored again with only the
gamebook's kickoff readings, it gains +0.20 against +0.21: the record does not lean on weather
nobody knew before kickoff. The model now uses kickoff readings for past games.

**Closing-line value.** Every pick now keeps the line at its first call, the closing line, and
how far the line moved toward the first call (`clv` in `log/picks.csv`, totals in
`log/scorecard.json`, one line in each game's journal). If the line keeps moving toward our
calls, that is evidence of an edge long before wins and losses can show one.

**More ideas, one at a time.** Each added to the current setup for its question, refit every
week, scored game for game. None holds in both windows, so nothing else changes:

| Idea | 2014-2022 | 2023 on |
|---|---:|---:|
| Spread: win chance against the spread (do the two markets disagree?) | +0.05 (p 0.21) | -0.07 |
| Spread: home underdogs | +0.06 (p 0.15) | -0.08 |
| Spread: key numbers 3 and 7, half-point lines | +0.03 | -0.06 |
| Spread: big favourites (10 or more) | +0.04 | +0.00 |
| Spread: new starting QB | +0.03 | -0.04 |
| Over/under: big spreads (blowouts slow down) | +0.00 | -0.02 |
| Over/under: first four weeks | +0.01 | -0.03 |
| Over/under: home underdogs | -0.00 | -0.00 |

The spread ideas that looked good in older seasons all turned in 2023 on, which is the pattern a
market that learns from its own past leaves behind.

**What runs live from the second round.** The pre-game starting-QB guess now runs every time
(`hbpredict/starters.py`, `log/starters.csv`), and an over/under model that uses it is logged
next to the real call as a trial with no say. Once enough games are played, its record and the
guess's hit rate show whether it should take over.

## 7. Fourth round: is the over/under default fragile?

The live code replayed week by week from 2015 (3,179 games), with the setting changed one at a
time. Gains are log-loss points per 100 games against the closing total; p is the chance of
a gain this size if the model had no edge (bootstrap by week).

| Setting | 2015 on | p | 2015-2022 | 2023 on |
|---|---:|---:|---:|---:|
| As shipped (shrink 1000, trained from 2008) | +0.17 | 0.007 | +0.16 | +0.20 |
| Less shrinking (300) | +0.21 | 0.02 | +0.15 | +0.32 |
| More shrinking (3000) | +0.11 | 0.004 | +0.11 | +0.10 |
| Trained from 2012 | +0.16 | 0.01 | +0.17 | +0.14 |
| Without weather | +0.05 | 0.10 | +0.03 | +0.09 |
| Without injuries | +0.13 | 0.02 | +0.17 | +0.05 |
| Without scoring ratings | +0.16 | 0.006 | +0.13 | +0.21 |

It holds under every setting. Weather carries most of it; injuries add the rest in recent
seasons.

**At real odds.** Betting every call at the usual -110 (break-even 52.4%) would have won 53.1%
of 3,179 bets, about +1% a bet, which is within the noise. The calls 2 points or more from 50%
won 55.7% of 795 (+6% a bet, p 0.03); the confident calls, 3 points or more, won 56.1% of 344
(+7% a bet, p 0.09; 8 of 12 seasons up, from -18% in 2017 to +43% in 2018). The confident line
stays at 3 points: moving it to 2 after seeing these numbers would be fitting to the past.
Real prices vary from -105 to -115, and a season can easily lose.

## 8. Fifth round: does the line overreact?

Team ratings built only from earlier games' closing lines (what the market itself said about
each offense and defense, recent games counting more) give the line you would expect this
week. The gap between this week's line and that one, plus three classic weather ideas, each
added one at a time to the current setup:

| Idea | 2014-2022 | 2023 on |
|---|---:|---:|
| Spread: this week's line against line-implied ratings | **+0.15 (p 0.02, 7 of 9)** | -0.16 (1 of 4) |
| Who wins: the same gap | -0.00 | -0.03 |
| Over/under: the same gap for totals | -0.03 | -0.01 |
| Over/under: wind hurts passing teams more | -0.01 | +0.01 |
| Over/under: a team that plays under a roof, outdoors in the cold | -0.01 | -0.01 |
| Over/under: cold hurts high totals more | -0.01 | -0.00 |
| Spread: a roof team in the cold | +0.02 | -0.03 |

The spread did overreact to recent results through 2022 (a line that jumped toward a team
covered less often), and that edge has turned around since 2023, like the other spread ideas.
Nothing changes.

## 9. Sixth round: rain or snow at kickoff

The gamebook's kickoff weather line (in nflverse play-by-play) says whether it was raining or
snowing. Since 2008, 220 outdoor games kicked off in rain and went over 39% of the time, against
lines about 1.6 points lower than usual; 46 kicked off in snow and went over 61%. Added to the
current over/under setup, refit every week (lab/round15_precip.py):

| Added | 2014-2022 | 2023 on |
|---|---:|---:|
| Rain or snow at kickoff | +0.00 (5 of 9) | **+0.16 (p 0.02, 4 of 4)** |
| Rain or snow mentioned at all, even as a chance | -0.02 | +0.09 |
| Snow only | -0.02 | +0.00 |

Rain helps since 2023 and did nothing in 2014-2022, so by the rule used all night (it has to
hold in both windows) it doesn't ship. The line already moves for rain in the forecast, and the
snow overs are too few to trust. The live setup would read rain from the forecast, which is
less sure than the gamebook, so the real gain would be smaller still. Nothing changes.

## 10. Seventh round: schedule spots, recent seasons, calibration

**Schedule spots for the over/under.** Each added alone to the current setup, refit every week
(lab/round16_schedule_totals.py). Division games (over 47.9% of 1,791) and night games (48.0% of
993) do lean under, but the line already prices it:

| Added | 2014-2022 | 2023 on |
|---|---:|---:|
| Division game | -0.01 | -0.03 |
| Night game | -0.01 | +0.02 |
| Week 13 on | +0.01 | -0.06 |
| Playoff game | -0.01 | -0.00 |
| Thursday short week | -0.01 | -0.01 |
| Denver altitude | -0.01 | -0.01 |
| Off a bye | -0.01 | -0.00 |

**Should recent seasons count more?** Training with older seasons faded (half-life 3, 5 or 8
seasons) changes nothing in 2014-2022 (+0.00 to +0.01) and is a little worse since 2023 (-0.01
to -0.06). Every season keeps the same weight (lab/round17_recency.py).

**Is the chance of an over calibrated?** Close. Calls of 51-53% went over 50.2% of 993 and calls
of 47-49% went over 44.7% of 535: the under calls were more right than the model said and the
over calls a little less, mostly from 2014-2022 (see below). Fitted after the fact, its nudge
would be about 1.2 times bigger. Not changed: the ridge settings tested in the fourth round cover
this, and sizing it after the fact would flatter the replay.

**Over calls or under calls?** Neither side carries the edge for good. From 2014 to 2022 the
under calls won (55% of 969 at any edge) and the over calls didn't (50%); since 2023 it's the
other way round (overs 58% of 140 at 2 points or more, unders 54% of 171). Both sides stay
(lab/round17b_sides.py).

## 11. Eighth round: pressure data

Pro Football Reference's weekly pressure numbers (free through nflverse, 2018 on): how often each
team's quarterback was pressured, how often its defense pressured the other one, and the
bad-throw rate, each averaged over the team's previous 8 games. Added one at a time to the
current setup for each question, refit every week (lab/round18_pressure.py), about 1,050 games
in each window:

| Added | 2019-2022 | 2023 on |
|---|---:|---:|
| Who wins: pressure edge | -0.03 | -0.01 |
| Who wins: bad-throw edge | -0.02 | -0.02 |
| Spread: pressure edge | +0.01 | -0.04 |
| Spread: bad-throw edge | -0.03 | -0.03 |
| Over/under: pressure in the game | -0.02 | +0.01 |
| Over/under: bad throws in the game | -0.00 | +0.01 |

Like play-by-play efficiency, the line already knows it. Nothing changes.

Two other checks couldn't be run from the build machine: archived weather forecasts (to score
the over/under model on what the forecast said a day or three ahead, as it runs live) and past
opening lines. Both services refused the connection. Going forward the live runs keep both: line moves in
`log/markets.csv` and each pick's first call in `log/picks.csv`, and each run's forecast stays
in the history of `data/weather.csv`.

## 12. What a bad stretch looks like (bankroll check)

The over/under default's calls since 2014, replayed in kickoff order at the usual -110 price
(lab/round19_bankroll.py). A unit is one flat stake.

| Bets | Record | Units | Per bet | Worst drawdown | Longest losing run | Seasons in the red |
|---|---:|---:|---:|---:|---:|---:|
| Confident (3+ points), 1 unit each | 200 of 365 (54.8%) | +16.8 | +4.6% | 15.2 units | 6 | 4 of 13 |
| 2+ points, 1 unit each | 469 of 861 (54.5%) | +34.4 | +4.0% | 27.1 units | 8 | 5 of 13 |

Confident calls by season, in units: 2014 +0.9, 2015 +0.8, 2016 -2.0, 2017 -2.5, 2018 +6.9,
2019 +0.8, 2020 -4.5, 2021 +3.9, 2022 +6.3, 2023 +4.2, 2024 -8.6, 2025 +2.8, 2026 so far +7.8
(13 of 17). The worst drawdown ran from late December 2023 to late October 2025, almost two seasons.

Staking a fraction of the Kelly amount from the model's own chance, set at the start of each
week: a quarter of Kelly averaged 1% of the bankroll a bet and grew 100 to 116, with a worst
drawdown of 17%; half Kelly grew it to 127 with a worst drawdown of 32%.

Simulated seasons of 28 confident bets:

| True win rate | Season ends in the red | Typical worst drawdown in a season | 1 season in 10 | Losing run of 5 or more |
|---|---:|---:|---:|---:|
| 56% | 32% | 4.2 units | 7.8 units | 22% of seasons |
| 55% | 36% | 4.4 units | 8.3 units | 24% of seasons |
| 52.4% (break-even) | 48% | 5.1 units | 9.0 units | 29% of seasons |

Even if the edge is real, about one season in three ends down, and a whole season can't tell a
real edge from none. That takes several seasons, or the closing-line record, which shows faster.

## 13. Ninth round: can the injury report say more?

Injuries are the over/under model's second-strongest input, so three finer readings of the same
free report were tried, each against the shipped reading (Out counts 1, Doubtful 0.75), refit
every week (lab/round20_injuries.py). The shipped reading was rebuilt from the raw files first
and matched exactly.

| Change | 2014-2022 | 2023 on |
|---|---:|---:|
| Over/under: Questionable counts 0.25 | -0.00 | -0.01 |
| Over/under: Questionable counts 0.5 if he missed practice, 0.15 if not | -0.00 | -0.01 |
| Over/under: missing playing time split into line, skill players, front seven, secondary | -0.02 (0 of 9) | **+0.07 (p 0.01, 4 of 4)** |
| Who wins: injury edge, shipped reading | -0.01 | +0.04 |
| Who wins: injury edge, Questionable by practice | -0.01 | +0.07 (p 0.12) |

Questionable players add nothing. Splitting by position helps since 2023 and hurt in every
season before, the same split as rain in the sixth round: recent seasons react more to who is
missing, which may be real or may be four seasons of luck. Nothing changes; the live log will
show which over the coming seasons.
