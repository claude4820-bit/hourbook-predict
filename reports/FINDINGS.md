# What we found: predicting NFL games against the betting line

*December 3, 2026. A plain-English summary of the backtests. The details and every number are in
[METHODS.md](METHODS.md).*

## The short version

The betting line is very hard to beat. After testing dozens of ideas on every season since 2008, one
thing beats it in a way that holds up: **calling the over/under from the weather, injuries and how
much each team scores.** Picking who wins and picking against the spread don't beat the line.

## How we tested

We replayed past seasons week by week. Each week the model learned only from games already
played, made its calls, and was scored against the closing line, the market's final word before
kickoff. We studied 2014 to 2022 and kept 2023 onward as a check: an idea only counted if it
helped in both. Free, public data only (nflverse, Open-Meteo weather), no paid feeds.

## What works: the over/under

- **What it uses:** wind, cold and whether there's a roof; how much of each team's regular
  playing time is out injured; and each team's recent scoring.
- **How good:** better than the closing total in both periods and in most seasons. The chance
  that this is luck is under 1%. It holds when the settings are changed, and it doesn't lean on
  anything that was only known after kickoff.
- **At betting odds:** its confident calls (3 points or more from 50-50) won 200 of 365 since
  2014, 54.8%, where 52.4% breaks even at the usual -110 price. That's about +5% a bet, but it
  isn't proven yet: the chance it's luck is about 1 in 5.
- **What a bad stretch looks like:** betting 1 unit on each confident call made +16.8 units since
  2014, but it once lost 15 units over almost two seasons (late 2023 to late 2025), and 4 of 13
  seasons ended down. Even with a real edge, about one season in three ends in the red.

It is now the study's default way to call the over/under. The old way is kept running beside it
and one setting switches back.

## What doesn't work

- **Who wins:** the current approach ties the line. Since 2023 it picked the winner 68.6% of the
  time against 67.9% for the market favourite, which is too close to call.
- **The spread:** no edge. Several ideas that worked through 2022 turned around from 2023 on,
  which is what a market that learns from its own past looks like.
- **Ideas that added nothing beyond the line:** detailed play-by-play efficiency, pass-rush
  pressure and bad throws, rest and travel, referees, head-to-head history, division and night
  games, late-season and playoff games, rain and snow, giving recent seasons more weight, and
  whether lines overreact. The line already knows these things.

## What's being tried live

- **A starting-quarterback guess:** a new starting quarterback, especially for the home team,
  points to the under. A guess made from the free depth chart and injury report was right on 106
  of 124 flags in 2025 and 2026 so far. A version of the over/under model that uses it runs live as a trial
  with no say in the picks, until its own record shows it helps.
- **Closing-line tracking:** every pick records the line when we first called it and the line at
  kickoff.

## What the live record will show in the next few weeks

A few weeks of wins and losses prove almost nothing: even a real 55% edge needs several seasons
to show up in the record. The quicker sign is the closing line. If the line keeps moving toward
our first calls more often than not over 50 to 100 games, that's real evidence of an edge. The
live record page ([LIVE.md](LIVE.md)) updates every run with both, plus how often the
quarterback guess was right.

*Past results don't promise future ones, real prices vary from book to book, and a single
season can easily lose.*
