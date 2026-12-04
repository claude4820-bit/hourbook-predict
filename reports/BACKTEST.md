# Backtest: Hourbook football model

Data through 2026-11-30. Variables version `f843dc1d4d` (64 variables in hbpredict/variables.py). Generated 2026-12-04T02:04:45Z.

How it was tested: variables were chosen on the 2015-2022 seasons only. Then, from 2023 week 1 to 2026 week 12, the model was refit every week on games played before that week and predicted that week's games. Nothing from the test weeks was used to build it.

## Moneyline (who wins)

| Model | Games | Picked winner | Brier (lower is better) | Log loss (lower is better) |
|---|---|---|---|---|
| AI (line + kept variables) | 1032 | 68.2% | 0.2092 | 0.6055 |
| Betting line alone | 1032 | 68.2% | 0.2102 | 0.6080 |
| Betting line, recalibrated | 1032 | 68.0% | 0.2101 | 0.6077 |
| Elo ratings alone | 1032 | 64.6% | 0.2213 | 0.6326 |
| AI without the line | 1032 | 64.1% | 0.2208 | 0.6312 |
| Always the home team | 1032 | 53.9% | 0.2493 | 0.6918 |

AI vs the line: saves 0.0025 log loss per game (90% range -0.0001 to 0.0049; better in 94% of resampled seasons).

Kept variables: Betting line (home win chance, de-vigged), Point margin this season, Win rate, last 5 games

How sure vs how often right (AI):

| AI's chance for its pick | Games | Expected | Actually right |
|---|---|---|---|
| 50-55% | 145 | 52.7% | 59.3% |
| 55-60% | 173 | 57.7% | 57.2% |
| 60-70% | 338 | 64.4% | 68.6% |
| 70-100% | 376 | 78.3% | 76.3% |

## Spread, totals and team-total props

These are close to coin flips by design. Breaking even needs 52.4% at the usual -110 price, and 58.3% at Hourbook's -140.

| Bet | Kept variables | All picks | Picks at 55%+ | Picks at 60%+ |
|---|---|---|---|---|
| Spread (cover) | Point margin this season, Head-to-head margin, last 5 meetings | 504-504 (50.0%) | 17-18 (48.6%) | – |
| Total points (over/under) | Wind (mph), Indoors (dome or closed roof), Windy (15 mph or more) | 560-467 (54.5%) | 148-114 (56.5%) | 19-8 (70.4%) |
| Team total points (prop) | Wind (mph), Opponent has a new starting QB | 1092-952 (53.4%) | 83-82 (50.3%) | 2-0 (100.0%) |

## Parlays (each week, the AI's most confident moneyline picks)

- 2 legs: hit 50 of 75 weeks. The AI expected 50.4, the line expected 48.9.
- 3 legs: hit 40 of 72 weeks. The AI expected 38.1, the line expected 36.3.

## Which variables helped (moneyline, added one at a time to the line)

Gain is log loss saved per 1,000 games on the 2015-2022 seasons; above 0.3 counts as helping.

| Variable | Gain | Seasons it helped (of 8) | Kept |
|---|---|---|---|
| Point margin this season | +0.70 | 6 | yes |
| Head-to-head margin, last 5 meetings | +0.18 | 4 |  |
| Spread (points home is favored by) | +0.13 | 6 |  |
| Night game | +0.07 | 5 |  |
| Indoors (dome or closed roof) | +0.04 | 4 |  |
| Head-to-head wins, last 5 meetings | +0.03 | 3 |  |
| Win rate, last 5 games | -0.01 | 5 | yes |
| West coast team in an early East game | -0.03 | 3 |  |
| Freezing (32 F or colder, outdoors) | -0.04 | 4 |  |
| Playoff game | -0.06 | 5 |  |
| Coach's games with the team (home minus away) | -0.07 | 3 |  |
| Elo rating gap (with home edge) | -0.09 | 3 |  |
| Rain during the game (mm) | -0.09 | 6 |  |
| Short week (Thursday game) | -0.10 | 3 |  |
| Point margin, last 8 games | -0.12 | 3 |  |
| Real rain (over 1 mm) | -0.12 | 5 |  |
| Point margin, last 3 games | -0.13 | 3 |  |
| Win or loss streak | -0.14 | 3 |  |
| Rest days (home minus away) | -0.16 | 3 |  |
| Points allowed, last 5 games | -0.18 | 2 |  |
| Visiting Denver or Mexico City | -0.19 | 3 |  |
| Away team coming off a bye | -0.23 | 4 |  |
| Referee's record with home teams | -0.24 | 3 |  |
| Temperature at kickoff (F) | -0.26 | 4 |  |
| Home team coming off a bye | -0.27 | 1 |  |
| Late in the season (week 13+) | -0.35 | 3 |  |
| New starting QB (away minus home) | -0.35 | 4 |  |
| Points scored, last 5 games | -0.36 | 2 |  |
| Time zones traveled (away minus home) | -0.36 | 3 |  |
| Each team's record with this referee | -0.38 | 3 |  |
| QB starts so far (home minus away) | -0.38 | 4 |  |
| Division rivals | -0.42 | 3 |  |
| Windy (15 mph or more) | -0.42 | 5 |  |
| Wind (mph) | -0.69 | 1 |  |
| Home field (not a neutral site) | -0.75 | 4 |  |
| Natural grass | -1.24 | 2 |  |

Top 5 for spread (cover): Point margin this season +0.98; Beat the spread by, last 5 games +0.35; Elo margin minus the spread +0.24; Point margin, last 3 games +0.24; Head-to-head margin, last 5 meetings +0.17

Top 5 for total points (over/under): Wind (mph) +2.91; Natural grass +0.61; Indoors (dome or closed roof) +0.31; Temperature at kickoff (F) +0.13; New starting QBs in the game +0.13

Top 5 for team total points (prop): Wind (mph) +1.78; Indoors +0.57; Opponent has a new starting QB +0.46; Playing at home +0.18; Team has a new starting QB +0.13
