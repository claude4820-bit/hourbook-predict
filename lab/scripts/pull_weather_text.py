"""Kickoff weather as the gamebook wrote it (nflverse play-by-play 'weather' text), one row a game.
Usage: python pull_weather_text.py FIRST LAST OUT.csv  (keeps only game_id, roof and the text)."""
import sys, time, urllib.request, tempfile, os
import pandas as pd
rows = []
for s in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
    url = f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{s}.parquet"
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "p.parquet")
        for i in range(3):
            try:
                urllib.request.urlretrieve(url, f); break
            except Exception as e:
                print("retry", s, e, flush=True); time.sleep(5)
        df = pd.read_parquet(f, columns=["game_id", "roof", "weather"])
    g = df.groupby("game_id").agg(roof=("roof", "first"), weather=("weather", "first")).reset_index()
    g["season"] = s
    rows.append(g)
    print(s, len(g), "games", int(g.weather.notna().sum()), "with weather text", flush=True)
pd.concat(rows).to_csv(sys.argv[3], index=False)
