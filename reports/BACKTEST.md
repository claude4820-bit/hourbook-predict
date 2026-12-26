# Backtest: Hourbook football model

Data through 2026-12-25. Variables version `f843dc1d4d` (64 variables in hbpredict/variables.py). Generated 2026-12-26T23:58:48Z.

How it was tested: variables were chosen on the 2015-2022 seasons only. Then, from 2023 week 1 to 2026 week 16, the model was refit every week on games played before that week and predicted that week's games. Nothing from the test weeks was used to build it.

## Moneyline (who wins)

| Model | Games | Picked winner | Brier (lower is better) | Log loss (lower is better) |
|---|---|---|---|---|
| AI (line + kept variables) | 1080 | 68.1% | 0.2096 | 0.6064 |
| Betting line alone | 1080 | 68.1% | 0.2103 | 0.6082 |
| Betting line, recalibrated | 1080 | 67.9% | 0.2103 | 0.6080 |
| Elo ratings alone | 1080 | 64.5% | 0.2202 | 0.6301 |
| AI without the line | 1080 | 64.1% | 0.2199 | 0.6292 |
| Always the home team | 1080 | 53.9% | 0.2493 | 0.6917 |

AI vs the line: saves 0.0019 log loss per game (90% range -0.0008 to 0.0044; better in 87% of resampled seasons).

Kept variables: Betting line (home win chance, de-vigged), Point margin this season, Win rate, last 5 games

How sure vs how often right (AI):

| AI's chance for its pick | Games | Expected | Actually right |
|---|---|---|---|
| 50-55% | 149 | 52.8% | 59.1% |
| 55-60% | 179 | 57.7% | 56.4% |
| 60-70% | 356 | 64.5% | 68.8% |
| 70-100% | 396 | 78.3% | 76.0% |

## Spread, totals and team-total props

These are close to coin flips by design. Breaking even needs 52.4% at the usual -110 price, and 58.3% at Hourbook's -140.

| Bet | Kept variables | All picks | Picks at 55%+ | Picks at 60%+ |
|---|---|---|---|---|
| Spread (cover) | Point margin this season, Head-to-head margin, last 5 meetings | 524-533 (49.6%) | 17-18 (48.6%) | – |
| Total points (over/under) | Wind (mph), Indoors (dome or closed roof), Windy (15 mph or more) | 590-486 (54.8%) | 143-112 (56.1%) | 19-8 (70.4%) |
| Team total points (prop) | Wind (mph), Opponent has a new starting QB | 1141-1001 (53.3%) | 87-87 (50.0%) | 3-0 (100.0%) |

## Parlays (each week, the AI's most confident moneyline picks)

- 2 legs: hit 53 of 79 weeks. The AI expected 53.2, the line expected 51.6.
- 3 legs: hit 42 of 76 weeks. The AI expected 40.2, the line expected 38.3.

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
| Rain during the game (mm) | -0.02 | 6 |  |
| West coast team in an early East game | -0.03 | 3 |  |
| Playoff game | -0.06 | 5 |  |
| Real rain (over 1 mm) | -0.07 | 5 |  |
| Coach's games with the team (home minus away) | -0.07 | 3 |  |
| Elo rating gap (with home edge) | -0.09 | 3 |  |
| Freezing (32 F or colder, outdoors) | -0.09 | 2 |  |
| Short week (Thursday game) | -0.10 | 3 |  |
| Point margin, last 8 games | -0.12 | 3 |  |
| Point margin, last 3 games | -0.13 | 3 |  |
| Win or loss streak | -0.14 | 3 |  |
| Rest days (home minus away) | -0.16 | 3 |  |
| Points allowed, last 5 games | -0.18 | 2 |  |
| Visiting Denver or Mexico City | -0.19 | 3 |  |
| Away team coming off a bye | -0.23 | 4 |  |
| Referee's record with home teams | -0.24 | 3 |  |
| Temperature at kickoff (F) | -0.25 | 4 |  |
| Home team coming off a bye | -0.27 | 1 |  |
| Late in the season (week 13+) | -0.35 | 3 |  |
| New starting QB (away minus home) | -0.35 | 4 |  |
| Points scored, last 5 games | -0.36 | 2 |  |
| Time zones traveled (away minus home) | -0.36 | 3 |  |
| Windy (15 mph or more) | -0.37 | 5 |  |
| Each team's record with this referee | -0.38 | 3 |  |
| QB starts so far (home minus away) | -0.38 | 4 |  |
| Division rivals | -0.42 | 3 |  |
| Wind (mph) | -0.49 | 1 |  |
| Home field (not a neutral site) | -0.75 | 4 |  |
| Natural grass | -1.24 | 2 |  |

Top 5 for spread (cover): Point margin this season +0.98; Beat the spread by, last 5 games +0.35; Elo margin minus the spread +0.24; Point margin, last 3 games +0.24; Head-to-head margin, last 5 meetings +0.17

Top 5 for total points (over/under): Wind (mph) +3.01; Natural grass +0.61; Rain during the game (mm) +0.57; Real rain (over 1 mm) +0.44; Indoors (dome or closed roof) +0.31

Top 5 for team total points (prop): Wind (mph) +1.82; Rain during the game (mm) +0.72; Indoors +0.57; Opponent has a new starting QB +0.46; Playing at home +0.18
