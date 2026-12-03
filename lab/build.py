"""Assemble the lab table: the study's own context and variables plus play-by-play,
weekly ratings and injuries. Cached at lab/cache/frame.pkl (not committed)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hbpredict import data, weather, variables as V  # noqa: E402
from lab import features as F  # noqa: E402

LAB_DATA = Path(os.environ.get("LAB_DATA", ROOT.parent / "lab-data"))
CACHE = ROOT / "lab" / "cache"


def build(save: bool = True) -> pd.DataFrame:
    t0 = time.time()
    g = data.load(str(ROOT / "data" / "games.csv"))
    g = weather.attach(g, weather.load_cache(ROOT / "data" / "weather.csv"))
    ctx = V.build_context(g)
    print(f"context {time.time()-t0:.0f}s", flush=True)
    gm = V.game_matrix(ctx, [n for n, v in V.REGISTRY.items() if v.kind == "game"]).add_prefix("v_")
    pbp = pd.read_csv(LAB_DATA / "pbp_team_games.csv")
    epa8 = F.epa_features(ctx, pbp, half_life=8).add_suffix("_h8")
    epa4 = F.epa_features(ctx, pbp, half_life=4)[["epa_net", "succ_net", "epa_sum"]].add_suffix("_h4")
    epa16 = F.epa_features(ctx, pbp, half_life=16)[["epa_net", "succ_net", "epa_sum"]].add_suffix("_h16")
    print(f"epa {time.time()-t0:.0f}s", flush=True)
    obs = F.team_obs(ctx, pbp)
    r = pd.DataFrame(index=ctx.index)
    for tau in (120, 300):
        mov = F.weekly_ratings(ctx, obs, "margin", tau_days=tau, lam=2.0, two_sided=False)
        r[f"rt_mov_{tau}"] = mov.a
        pts = F.weekly_ratings(ctx, obs, "pts", tau_days=tau, lam=2.0, two_sided=True)
        r[f"rt_pts_margin_{tau}"] = pts.a - pts.b
        r[f"rt_pts_total_{tau}"] = pts.a + pts.b
        ep = F.weekly_ratings(ctx, obs, "off_epa", tau_days=tau, lam=2.0, two_sided=True)
        r[f"rt_epa_{tau}"] = ep.a - ep.b
        r[f"rt_epa_sum_{tau}"] = ep.a + ep.b
        su = F.weekly_ratings(ctx, obs, "off_success", tau_days=tau, lam=2.0, two_sided=True)
        r[f"rt_succ_{tau}"] = su.a - su.b
        print(f"ratings tau {tau} {time.time()-t0:.0f}s", flush=True)
    inj = pd.read_csv(LAB_DATA / "injuries_raw.csv.gz", low_memory=False)
    snaps = pd.read_csv(LAB_DATA / "snaps_raw.csv.gz", low_memory=False)
    ij = F.injury_features(ctx, inj, snaps)
    print(f"injuries {time.time()-t0:.0f}s", flush=True)
    frame = pd.concat([ctx, gm, epa8, epa4, epa16, r, ij], axis=1)
    frame = frame.loc[:, ~frame.columns.duplicated()]
    if save:
        CACHE.mkdir(parents=True, exist_ok=True)
        frame.to_pickle(CACHE / "frame.pkl")
    print(f"frame {frame.shape} in {time.time()-t0:.0f}s", flush=True)
    return frame


if __name__ == "__main__":
    build()
