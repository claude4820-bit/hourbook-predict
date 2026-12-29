# Backtest: Hourbook football model

Data through 2026-12-27. Variables version `f843dc1d4d` (64 variables in hbpredict/variables.py). Generated 2026-12-29T03:12:27Z.

How it was tested: variables were chosen on the 2015-2022 seasons only. Then, from 2023 week 1 to 2026 week 16, the model was refit every week on games played before that week and predicted that week's games. Nothing from the test weeks was used to build it.

## Moneyline (who wins)

| Model | Games | Picked winner | Brier (lower is better) | Log loss (lower is better) |
|---|---|---|---|---|
| AI (line + kept variables) | 1091 | 68.2% | 0.2094 | 0.6060 |
| Betting line alone | 1091 | 68.2% | 0.2101 | 0.6078 |
| Betting line, recalibrated | 1091 | 68.0% | 0.2100 | 0.6075 |
| Elo ratings alone | 1091 | 64.4% | 0.2207 | 0.6312 |
| AI without the line | 1091 | 63.9% | 0.2204 | 0.6302 |
| Always the home team | 1091 | 53.8% | 0.2494 | 0.6919 |

AI vs the line: saves 0.0018 log loss per game (90% range -0.0008 to 0.0043; better in 87% of resampled seasons).

Kept variables: Betting line (home win chance, de-vigged), Point margin this season, Win rate, last 5 games

How sure vs how often right (AI):

| AI's chance for its pick | Games | Expected | Actually right |
|---|---|---|---|
| 50-55% | 152 | 52.8% | 59.9% |
| 55-60% | 180 | 57.7% | 56.1% |
| 60-70% | 360 | 64.5% | 69.2% |
| 70-100% | 399 | 78.3% | 75.9% |

## Spread, totals and team-total props

These are close to coin flips by design. Breaking even needs 52.4% at the usual -110 price, and 58.3% at Hourbook's -140.

| Bet | Kept variables | All picks | Picks at 55%+ | Picks at 60%+ |
|---|---|---|---|---|
| Spread (cover) | Point margin this season, Head-to-head margin, last 5 meetings | 527-540 (49.4%) | 17-18 (48.6%) | – |
| Total points (over/under) | Wind (mph), Indoors (dome or closed roof), Windy (15 mph or more) | 592-495 (54.5%) | 144-111 (56.5%) | 19-8 (70.4%) |
| Team total points (prop) | Wind (mph), Opponent has a new starting QB | 1151-1013 (53.2%) | 86-86 (50.0%) | 3-0 (100.0%) |

## Parlays (each week, the AI's most confident moneyline picks)

- 2 legs: hit 53 of 79 weeks. The AI expected 53.3, the line expected 51.7.
- 3 legs: hit 41 of 76 weeks. The AI expected 40.4, the line expected 38.5.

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
