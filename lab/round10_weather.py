"""Second round, 3: is the published over/under replay flattered by weather measured during
play? Past games use the Open-Meteo archive (strongest wind over the 3 hours of play), which
partly happened after kickoff. The gamebook's own temperature and wind are read at kickoff.
Score the replay both ways: archive first (as published) and gamebook first (honest)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hbpredict import data, weather, injuries, variables as V, totals_model as TM  # noqa: E402
from lab.round7_check import boot  # noqa: E402

g = data.load(ROOT / "data" / "games.csv")
g = weather.attach(g, weather.load_cache(ROOT / "data" / "weather.csv"))
g = injuries.attach(g, injuries.load_cache(ROOT / "data" / "injuries.csv"))
ctx = V.build_context(g)
x = TM.frame(ctx)
hon = x.copy()
played = ctx.played & ~ctx.indoor
gt, gw = pd.to_numeric(ctx.temp, errors="coerce"), pd.to_numeric(ctx.wind, errors="coerce")
hon.loc[played & gt.notna(), "temp_f"] = gt
hon.loc[played & gw.notna(), "wind_mph"] = gw
hon["cold"] = ((hon.temp_f <= 32) & ~ctx.indoor).astype(float).where(hon.temp_f.notna())
hon["windy"] = (hon.wind_mph >= 15).astype(float).where(hon.wind_mph.notna())
src = np.where(~played, "indoor/unplayed", np.where(gw.notna(), "gamebook", "archive"))
print("outdoor played games 2023 on, wind source:",
      pd.Series(src[(ctx.season >= 2023) & played]).value_counts().to_dict())
rr = {}
for name, xx in (("archive first (published)", x), ("gamebook first (kickoff only)", hon)):
    r = TM.replay(ctx, xx)
    s = TM.summary(r)
    rr[name] = r
    print(f"{name}: n={s['n']} vs line {s['vs_market']:+.3f} (se {s['se']}) confident {s['confident']['won']}/{s['confident']['n']} "
          f"seasons {s['seasons_up']}/{s['seasons']} {s['by_season']}")
a, b = rr.values()
z = a.merge(b, on=["game_id", "season", "week", "y"], suffixes=("_a", "_b"))
for nm, col in (("archive", "p_a"), ("gamebook", "p_b")):
    p = np.clip(z[col].to_numpy(), 1e-6, 1 - 1e-6)
    z[nm] = (np.log(2) + z.y * np.log(p) + (1 - z.y) * np.log(1 - p)) * 100
z["K"] = z.season * 100 + z.week
for nm in ("archive", "gamebook"):
    r = boot(z[nm], z.K)
    print(f"{nm}: gain {r['mean']:+.3f}, 90% {r['lo90']:+.3f}..{r['hi90']:+.3f}, p={r['p_not_better']:.3f}")
