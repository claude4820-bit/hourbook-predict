# Betting against the public: the last two NFL seasons

**Short answer:** no. Betting against where the crowd piles in did not make money in 2024 and 2025,
on spreads, totals, moneylines or parlays. Nothing cleared the 52.4% you need to beat -110, and the
teams that looked good to fade one season did not stay that way the next.

Made by `lab/fade_public.py` (Dec 6 2026). 570 games (2024 and 2025, playoffs included), checked
against 2014-2023 (2,725 games) and 2026 so far (187 games).

## What "the public" means here

There is no free game-by-game history of real betting splits (share of bets and of money on each
side). Action Network keeps its history behind its paid tier, DraftKings Network posts its splits
as pictures, and nothing was paid for or signed up to. So the public side is stood in for by the
well-known places casual money goes, each rule written down before any result was looked at:

- **Favourites** (all, road, 7+ points, in stand-alone night games): bet the underdog.
- **Popular teams** (KC, DAL, PHI, SF, GB, PIT, the teams that draw the most tickets): bet their opponent.
- **Hot team** (won its last game by 14+): bet the opponent.
- **Heavy public**: a side carrying three or more of those signs more than the other side; bet the other side.
- **Overs** (all, night games, totals of 47+): bet the under.

Lines and prices are nflverse's closing numbers, with the real juice on each side. Opening lines
are not in any free file this machine can reach, so the "line moved against the public" version
could not be tested.

**One real-split check from outside:** VSiN tracked DraftKings' majority side for 2024
(published Sept 2025). The majority of money went 141-131 against the spread (51.8%), the majority
of tickets 140-130 (51.9%), and on totals 143-133 by money and 147-131 by tickets. So fading the
real DraftKings crowd lost in 2024 too. Their narrower spots (68%+ of the money on one side,
divisional games) did favour fading, but those are a few picked slices from many.

## Key numbers, 2024-25

| Bet against the public | Record | Win % | Profit per $100 bet |
|---|---|---|---|
| Every underdog, spread | 279-286-5 | 49.4% | -$5.70 |
| Every under | 267-300-3 | 47.1% | -$10.00 |
| Every underdog, moneyline | 181-388 | 31.8% (priced to win 33.8%) | -$11.90 |
| Best rule: popular team favoured, take the dog | 69-57 | 54.8% | +$4.50 |
| Heavy public, take the other side | 105-94 | 52.8% | +$0.70 |
| 2-team parlays of underdogs (spread) | 3,902 combos | 25.2% hit | -$9.10 |
| 3-team parlays of underdogs (spread) | 17,097 combos | 12.7% hit | -$12.90 |
| 2-team parlays of unders | 3,902 combos | 22.8% hit | -$17.40 |
| 2-team parlays of moneyline dogs | 3,902 combos | 10.3% hit | -$19.70 |

The one rule above zero, fading a popular team when it is favoured, went 50.3% from 2014 to 2023
and 16-20 so far in 2026. Its 95% range in 2024-25 runs from -9% to +20% per bet, so +4.5% is well
inside luck. To tell a real edge that size from luck takes about 1,200 bets, which is about 19
seasons of that rule.

## Team by team

Ram's way: for each team, every game it was favoured (where the public usually is), bet the other
side against the spread.

- Best to fade over the two seasons: DAL 10-3 (+47%), KC 20-11 (+23%), TB 13-8, NYJ 8-5, ATL 11-7.
- Worst to fade: NE 4-10, CHI 3-7-1, DET 10-17-1, LAC 10-16, SEA 9-14.
- Only one team of 32 passes a 5% test (TEN, 5-0-1 in six games), where about two would by luck
  alone. None survives once the 32 tries are counted.
- It does not carry over. The five best teams to fade in 2024 (CLE, TEN, SEA, NO, JAX) went
  10-24 against the spread in 2025 (-44%). The five best over 2024-25 (DAL, KC, TB, NYJ, ATL) are
  13-13 in 2026 so far. Across eleven pairs of seasons since 2014, a team's fade result one year has
  no link to the next (average correlation -0.02; 2024 to 2025 was -0.46).

## How many things were tried

20 straight-bet rules, 14 parlay groups and 64 team tests (spread and moneyline), 98 slices of the
two seasons. At a 5% bar about five would look good by luck. One did.

## Why it doesn't work, and what might

- Books don't need the larger side to lose. They take about 4.5% of every bet through the -110
  juice, so on a 50/50 game both sides lose. And parlays hold far more.
- Closing lines already lean against the public. Underdogs covered 52.1% from 2014 to 2023
  (a real tilt, p about 0.015) but still under the 52.4% needed, and in 2024-25 favourites covered
  more. Popular teams covered 53% from 2014 to 2023, so fading them lost over ten years.
- The public's own favourite moneyline parlays were about even in 2024-25 (-0.7% for 2 legs,
  +0.8% for 3), which is why fading them as dog parlays lost 20-24%.
- What could still have an edge needs data this study doesn't have: real splits at the time of the
  bet, and opening lines, to bet early when the line moves against the ticket count. The live run
  has saved line moves since Dec 3 2026 (`log/markets.csv`), so that version can be tested going
  forward once there are enough games.

## Full tables

Win % leaves out pushes. "p vs breakeven" is the chance of a record this good or better if the
true rate were 52.4%. The 95% range resamples whole weeks. Moneyline "Market said" is the win
rate the prices promised with the bookmaker's margin taken out.

### Spreads (bet against the public side)

| Fade rule | Bets | W-L-P | Win % | ROI at -110 | ROI at real price | 95% range (real) | p vs breakeven | 2014-23 win % | 2026 so far win % |
|---|---|---|---|---|---|---|---|---|---|
| favourites | 570 | 279-286-5 | 49.4% | -5.7% | -5.3% | -14% to +4% | 0.929 | 52.1% (2721) | 47.2% (187) |
| road favourites | 235 | 119-115-1 | 50.9% | -2.9% | -2.6% | -15% to +10% | 0.703 | 50.8% (986) | 39.7% (76) |
| big favourites | 150 | 79-71-0 | 52.7% | +0.5% | +1.0% | -14% to +16% | 0.505 | 50.9% (799) | 51.2% (46) |
| popular teams | 180 | 94-84-2 | 52.8% | +0.8% | +1.2% | -10% to +14% | 0.485 | 46.8% (880) | 45.6% (60) |
| popular favourite | 126 | 69-57-0 | 54.8% | +4.5% | +5.2% | -9% to +20% | 0.328 | 50.3% (596) | 44.4% (37) |
| night favourite | 127 | 56-69-2 | 44.8% | -14.2% | -14.0% | -30% to +2% | 0.963 | 52.9% (559) | 59.5% (39) |
| hot team | 150 | 72-77-1 | 48.3% | -7.7% | -7.5% | -23% to +7% | 0.859 | 51.7% (752) | 55.1% (50) |
| heavy public | 199 | 105-94-0 | 52.8% | +0.7% | +1.1% | -11% to +13% | 0.486 | 49.0% (900) | 55.6% (56) |

### Totals (bet the under)

| Fade rule | Bets | W-L-P | Win % | ROI at -110 | ROI at real price | 95% range (real) | p vs breakeven | 2014-23 win % | 2026 so far win % |
|---|---|---|---|---|---|---|---|---|---|
| overs | 570 | 267-300-3 | 47.1% | -10.0% | -9.9% | -19% to -2% | 0.995 | 52.2% (2725) | 47.6% (187) |
| night overs | 127 | 64-61-2 | 51.2% | -2.2% | -1.6% | -18% to +16% | 0.639 | 54.0% (559) | 48.7% (39) |
| high totals | 171 | 82-87-2 | 48.5% | -7.3% | -6.8% | -22% to +8% | 0.860 | 52.3% (1013) | 43.3% (60) |

### Moneylines (bet the public side's opponent to win outright)

| Fade rule | Bets | W-L | Win % | Market said | ROI at real price | 95% range | 2014-23 ROI | 2026 so far ROI |
|---|---|---|---|---|---|---|---|---|
| favourites | 570 | 181-388 | 31.8% | 33.8% | -11.9% | -24% to +1% | -2.8% | -9.6% |
| road favourites | 235 | 77-157 | 32.9% | 35.9% | -13.8% | -29% to +1% | -3.9% | -24.4% |
| popular teams | 180 | 73-107 | 40.6% | 42.7% | -7.6% | -25% to +11% | -11.7% | -24.2% |
| night favourite | 127 | 40-86 | 31.7% | 34.9% | -10.9% | -34% to +15% | -4.0% | +29.7% |
| hot team | 150 | 64-86 | 42.7% | 42.9% | -9.0% | -25% to +8% | -3.2% | +6.6% |
| heavy public | 199 | 61-137 | 30.8% | 30.0% | -5.0% | -26% to +16% | -11.6% | +9.3% |
| dogs +100 to +149 | 195 | 79-116 | 40.5% | 43.1% | -10.1% | -25% to +5% | -0.5% | -14.6% |
| dogs +150 to +249 | 191 | 54-137 | 28.3% | 33.3% | -19.0% | -40% to +2% | +2.6% | -11.6% |
| dogs +250 and up | 158 | 33-124 | 21.0% | 20.5% | -9.5% | -37% to +20% | -12.2% | +0.4% |

### Parlays, 2024-25 (every combination of that week's fade bets)

| Parlay of | Legs | Parlays | Hit % | ROI at real price | 95% range | ROI at -110 | Weeks in profit |
|---|---|---|---|---|---|---|---|
| spread: favourites | 2 | 3,902 | 25.2% | -9.1% | -25% to +8% | -9.9% | 43% |
| spread: favourites | 3 | 17,097 | 12.7% | -12.9% | -35% to +11% | -14.0% | 40% |
| spread: heavy public | 2 | 490 | 28.8% | +5.9% | -18% to +31% | +4.9% | 53% |
| spread: heavy public | 3 | 779 | 15.3% | +8.7% | -35% to +59% | +6.3% | 31% |
| total: overs | 2 | 3,902 | 22.8% | -17.4% | -33% to -1% | -17.8% | 29% |
| total: overs | 3 | 17,097 | 11.1% | -23.8% | -45% to +1% | -24.3% | 30% |
| total: night overs | 2 | 149 | 28.2% | +2.2% | -40% to +50% | +0.4% | 39% |
| total: night overs | 3 | 75 | 17.3% | +24.7% | -66% to +135% | +20.6% | 19% |
| moneyline: favourites | 2 | 3,902 | 10.3% | -19.7% | -42% to +6% | - | 33% |
| moneyline: favourites | 3 | 17,097 | 3.4% | -24.1% | -58% to +16% | - | 18% |
| moneyline: dogs +100 to +149 | 2 | 441 | 14.7% | -27.4% | -48% to -5% | - | 34% |
| moneyline: dogs +100 to +149 | 3 | 610 | 3.9% | -57.2% | -77% to -36% | - | 16% |
| the public's parlay: moneyline favourites | 2 | 3,902 | 47.0% | -0.7% | -14% to +14% | - | 45% |
| the public's parlay: moneyline favourites | 3 | 17,097 | 32.4% | +0.8% | -19% to +23% | - | 42% |

### Team by team, 2024-25: bet against each team every time it was favoured (spread)

| Team | Games | Favoured | Won as favourite | Fade record (W-L-P) | Fade win % | ROI at -110 | p vs breakeven | Fade on moneyline (W-L, ROI) |
|---|---|---|---|---|---|---|---|---|
| CAR | 35 | 3 | 0 | 3-0-0 | 100.0% | +90.9% | 0.144 | 3-0, +148.0% |
| TEN | 34 | 6 | 1 | 5-0-1 | 100.0% | +75.8% | 0.039 | 5-1, +83.5% |
| CLE | 34 | 7 | 1 | 6-1-0 | 85.7% | +63.6% | 0.080 | 6-1, +102.7% |
| DAL | 34 | 13 | 6 | 10-3-0 | 76.9% | +46.9% | 0.065 | 7-6, +37.5% |
| NYG | 34 | 3 | 1 | 2-1-0 | 66.7% | +27.3% | 0.536 | 2-1, +88.0% |
| KC | 37 | 31 | 21 | 20-11-0 | 64.5% | +23.2% | 0.120 | 10-21, -16.6% |
| TB | 35 | 21 | 13 | 13-8-0 | 61.9% | +18.2% | 0.257 | 8-13, +11.0% |
| NYJ | 34 | 13 | 5 | 8-5-0 | 61.5% | +17.5% | 0.353 | 8-5, +59.9% |
| ATL | 34 | 18 | 10 | 11-7-0 | 61.1% | +16.7% | 0.308 | 8-10, +30.1% |
| ARI | 34 | 10 | 5 | 6-4-0 | 60.0% | +14.5% | 0.437 | 5-5, +42.0% |
| GB | 36 | 27 | 17 | 16-11-0 | 59.3% | +13.1% | 0.302 | 9-17, +9.8% |
| IND | 34 | 16 | 11 | 9-7-0 | 56.2% | +7.4% | 0.478 | 5-11, -15.6% |
| HOU | 38 | 21 | 17 | 11-9-1 | 55.0% | +4.8% | 0.497 | 4-17, -51.0% |
| MIA | 34 | 15 | 10 | 8-7-0 | 53.3% | +1.8% | 0.574 | 5-10, -26.9% |
| LV | 34 | 6 | 3 | 3-3-0 | 50.0% | -4.5% | 0.700 | 3-3, +23.5% |
| NO | 34 | 8 | 5 | 4-4-0 | 50.0% | -4.5% | 0.687 | 3-5, -0.4% |
| BUF | 39 | 29 | 22 | 14-15-0 | 48.3% | -7.8% | 0.735 | 7-22, -24.8% |
| BAL | 36 | 32 | 20 | 15-17-0 | 46.9% | -10.5% | 0.788 | 12-20, +9.9% |
| PHI | 39 | 33 | 23 | 15-18-0 | 45.5% | -13.2% | 0.834 | 10-23, -13.6% |
| PIT | 36 | 16 | 10 | 7-9-0 | 43.8% | -16.5% | 0.827 | 6-10, -4.8% |
| DEN | 37 | 21 | 19 | 9-12-0 | 42.9% | -18.2% | 0.863 | 2-19, -78.3% |
| JAX | 35 | 14 | 10 | 6-8-0 | 42.9% | -18.2% | 0.837 | 4-10, -40.1% |
| CIN | 34 | 19 | 13 | 8-11-0 | 42.1% | -19.6% | 0.870 | 6-13, +4.7% |
| MIN | 35 | 21 | 15 | 8-12-1 | 40.0% | -22.5% | 0.909 | 6-15, -35.9% |
| WAS | 37 | 15 | 11 | 6-9-0 | 40.0% | -23.6% | 0.889 | 4-11, -15.9% |
| SF | 36 | 25 | 17 | 10-15-0 | 40.0% | -23.6% | 0.925 | 8-17, -13.2% |
| LA | 39 | 25 | 20 | 10-15-0 | 40.0% | -23.6% | 0.925 | 5-20, -28.9% |
| SEA | 37 | 23 | 21 | 9-14-0 | 39.1% | -25.3% | 0.931 | 2-21, -73.9% |
| LAC | 36 | 26 | 18 | 10-16-0 | 38.5% | -26.6% | 0.947 | 8-18, -27.8% |
| DET | 35 | 28 | 21 | 10-17-1 | 37.0% | -28.2% | 0.964 | 7-21, -5.4% |
| CHI | 36 | 11 | 9 | 3-7-1 | 30.0% | -38.8% | 0.960 | 2-9, -44.5% |
| NE | 38 | 14 | 13 | 4-10-0 | 28.6% | -45.5% | 0.981 | 1-13, -83.6% |
