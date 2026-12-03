"""Injury reports (2009+) and snap counts (2012+) from nflverse -> per team-game injury cost."""
import os
import urllib.request, time, re
import pandas as pd, numpy as np
RAW = os.path.join(os.environ.get("LAB_DATA", "lab-data"), "raw")
BASE = "https://github.com/nflverse/nflverse-data/releases/download"
FR = {"STL": "LA", "SD": "LAC", "OAK": "LV", "LAR": "LA"}
def get(url, f):
    for i in range(3):
        try:
            urllib.request.urlretrieve(url, f); return True
        except Exception as e:
            print("retry", url, e); time.sleep(5)
    return False
def norm(n):
    n = str(n).lower()
    n = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", n)
    return re.sub(r"[^a-z]", "", n)
inj, snaps = [], []
for s in range(2012, 2027):
    fi, fs = f"{RAW}/inj_{s}.csv", f"{RAW}/snaps_{s}.csv"
    if get(f"{BASE}/injuries/injuries_{s}.csv", fi):
        d = pd.read_csv(fi, low_memory=False); d["season"] = s; inj.append(d)
    if get(f"{BASE}/snap_counts/snap_counts_{s}.csv", fs):
        d = pd.read_csv(fs, low_memory=False); snaps.append(d)
    print(s, flush=True)
inj = pd.concat(inj, ignore_index=True)
snaps = pd.concat(snaps, ignore_index=True)
inj.to_csv(os.path.join(os.environ.get("LAB_DATA", "lab-data"), "injuries_raw.csv.gz"), index=False)
snaps.to_csv(os.path.join(os.environ.get("LAB_DATA", "lab-data"), "snaps_raw.csv.gz"), index=False)
print(inj.shape, snaps.shape)
print(inj.columns.tolist()); print(snaps.columns.tolist())
print(inj.report_status.value_counts().head(10))
