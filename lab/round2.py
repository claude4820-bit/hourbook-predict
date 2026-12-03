"""Round 2: tune how hard each family is shrunk (on development years only), then try
weekly refits and small combinations. Holdout numbers are reported, never used to choose."""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab import bakeoff as B  # noqa: E402
from lab.round1 import fam, tfam, old_side, new_side, old_tot, new_tot  # noqa: E402

f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
GRID = [30, 100, 300, 1000, 3000]
fams = dict(fam)
fams["old_all"] = old_side
fams["new_all"] = new_side
fams["kitchen"] = old_side + new_side
fams["form_mov"] = fam["form"] + fam["mov_ratings"]
fams["form_mov_inj"] = fam["form"] + fam["mov_ratings"] + fam["injuries"]
fams["form_ratings_epa_inj"] = fam["form"] + fam["mov_ratings"] + fam["pts_ratings"] + fam["epa_ratings"] + fam["injuries"]
tf = dict(tfam)
tf["t_old_all"] = old_tot
tf["t_new_all"] = new_tot
tf["t_kitchen"] = old_tot + new_tot
tf["t_weather_inj"] = tfam["t_weather"] + tfam["t_injuries"]
tf["t_weather_inj_pts"] = tfam["t_weather"] + tfam["t_injuries"] + tfam["t_pts_ratings"]

out = {}
for q, families in (("ml", fams), ("spread", fams), ("totals", tf)):
    d = B.question(f, q)
    out[q] = {}
    for name, cols in families.items():
        best = None
        for r in GRID:
            p = B.m_logit(cols, ridge=r)(d)
            dev = B.score(d, p, B.DEV)
            if best is None or dev["gain"] > best[1]["gain"]:
                best = (r, dev, p)
        r, dev, p = best
        hold = B.score(d, p, B.HOLD)
        out[q][name] = {"ridge": r, "dev": dev, "hold": hold}
        print(f"{q:7s} {name:22s} ridge {r:5d} dev {dev['gain']:+.2f}±{dev['se']:.2f} ({dev['seasons_up']}/{dev['seasons']} up) "
              f"hold {hold['gain']:+.2f}±{hold['se']:.2f} ({hold['seasons_up']}/{hold['seasons']} up)", flush=True)
json.dump(out, open(ROOT / "lab/cache/round2.json", "w"), indent=1)
