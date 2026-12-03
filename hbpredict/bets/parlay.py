"""Parlays: every leg has to hit. The chance is the legs' chances multiplied
together (legs from different games are treated as independent).

The backtest builds, each week, a 2-leg and a 3-leg moneyline parlay from the
model's most confident picks and checks how often they really hit.
"""
import numpy as np

NAME = "parlay"
LABEL = "Parlay"


def chance(leg_probs):
    p = 1.0
    for x in leg_probs:
        p *= float(x)
    return p


def weekly(preds, legs):
    """preds: one week's moneyline rows with p (model), m (market), y (home won).
    Returns the parlay of the `legs` most confident picks, or None."""
    if len(preds) < legs:
        return None
    d = preds.assign(conf=np.maximum(preds.p, 1 - preds.p)).sort_values("conf", ascending=False).head(legs)
    pick_home = d.p >= 0.5
    model = chance(d.conf)
    market = chance(np.where(pick_home, d.m, 1 - d.m))
    hit = bool(np.all(pick_home.to_numpy() == (d.y.to_numpy() > 0.5)))
    return {"model": model, "market": market, "hit": hit}
