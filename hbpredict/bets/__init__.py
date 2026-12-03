"""One file per bet type. Each lists the variables (from variables.py) it may use."""
from . import moneyline, spread, totals, props, parlay

GAME_BETS = [moneyline, spread, totals]
SIDE_BETS = [props]
ALL = [moneyline, spread, totals, props]
