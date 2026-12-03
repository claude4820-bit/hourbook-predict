"""Download nflverse play-by-play one season at a time and keep only team-game efficiency."""
import os
import sys, os, time, urllib.request
import pandas as pd, numpy as np
RAW = os.path.join(os.environ.get("LAB_DATA", "lab-data"), "raw")
OUT = os.path.join(os.environ.get("LAB_DATA", "lab-data"), "pbp_team_games.csv")
COLS = ["game_id","season","week","season_type","posteam","defteam","play_type","epa","success","pass","rush",
        "down","wp","qb_epa","interception","fumble_lost","sack","yards_gained","qtr","home_team","away_team"]
def agg(df, side):
    g = df.groupby(["game_id", side])
    out = pd.DataFrame({
        "plays": g.size(),
        "epa": g.epa.mean(),
        "success": g.success.mean(),
        "pass_epa": df[df["pass"] == 1].groupby(["game_id", side]).epa.mean(),
        "rush_epa": df[df["rush"] == 1].groupby(["game_id", side]).epa.mean(),
        "early_epa": df[df.down.isin([1, 2])].groupby(["game_id", side]).epa.mean(),
        "neutral_epa": df[df.wp.between(0.1, 0.9)].groupby(["game_id", side]).epa.mean(),
        "pass_rate": df[df.wp.between(0.2, 0.8) & df.down.isin([1, 2])].groupby(["game_id", side])["pass"].mean(),
        "turnovers": g.interception.sum() + g.fumble_lost.sum(),
        "sacks": g.sack.sum(),
    })
    return out
rows = []
for s in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
    f = f"{RAW}/pbp_{s}.parquet"
    url = f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{s}.parquet"
    for i in range(3):
        try:
            urllib.request.urlretrieve(url, f); break
        except Exception as e:
            print("retry", s, e); time.sleep(5)
    df = pd.read_parquet(f, columns=COLS)
    df = df[df.play_type.isin(["pass", "run"]) & df.epa.notna() & df.posteam.notna()]
    off = agg(df, "posteam").add_prefix("off_").reset_index().rename(columns={"posteam": "team"})
    de = agg(df, "defteam").add_prefix("def_").reset_index().rename(columns={"defteam": "team"})
    m = off.merge(de, on=["game_id", "team"], how="outer")
    m["season"] = s
    rows.append(m)
    os.remove(f)
    print(s, len(df), "plays", len(m), "team-games", flush=True)
pd.concat(rows).to_csv(OUT, index=False)
print("saved", OUT)
