"""Eighth round: does free pressure data (Pro Football Reference via nflverse, 2018 on) add
anything to the line? Team pressure allowed and pressure made, and bad-throw rate, averaged over
each team's previous 8 games. Tested for all three questions, one at a time."""
import glob
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lab import bakeoff as B  # noqa: E402
from lab.round7_check import boot  # noqa: E402
from hbpredict.model import Logit  # noqa: E402

src = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/lab/pfr"
p = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(f"{src}/pass_*.csv"))])
p["drop"] = p.times_pressured / p.times_pressured_pct.replace(0, np.nan)
t = p.groupby(["game_id", "season", "week", "team", "opponent"], as_index=False)[
    ["times_pressured", "drop", "passing_bad_throws"]].sum(min_count=1)
t["allowed"] = t.times_pressured / t["drop"]
t["bad"] = t.passing_bad_throws / t["drop"]
opp = t[["game_id", "team", "allowed"]].rename(columns={"team": "opponent", "allowed": "made"})
t = t.merge(opp, on=["game_id", "opponent"], how="left").sort_values(["team", "season", "week"])
for c in ("allowed", "made", "bad"):
    t[c + "8"] = t.groupby("team")[c].transform(lambda s: s.shift().rolling(8, min_periods=4).mean())
k = t[["game_id", "team", "allowed8", "made8", "bad8"]]
f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
f = f.merge(k.add_prefix("h_").rename(columns={"h_game_id": "game_id", "h_team": "home"}), on=["game_id", "home"], how="left")
f = f.merge(k.add_prefix("a_").rename(columns={"a_game_id": "game_id", "a_team": "away"}), on=["game_id", "away"], how="left")
f.index = range(len(f))
f["press_sum"] = f.h_allowed8 + f.a_made8 + f.a_allowed8 + f.h_made8
f["press_net"] = (f.a_allowed8 + f.h_made8) - (f.h_allowed8 + f.a_made8)
f["bad_sum"] = f.h_bad8 + f.a_bad8
f["bad_net"] = f.a_bad8 - f.h_bad8
print("coverage by season:", f.groupby("season").press_sum.apply(lambda s: round(s.notna().mean(), 2)).loc[2018:].to_dict())


def m_all(cols, ridge):
    """Weekly refit like the bake-off, but keeps columns that only exist from 2018 (missing = average)."""
    def run(d):
        out = pd.Series(np.nan, index=d.index)
        for kk in sorted(d.K[d.season.isin(B.TEST)].unique()):
            tr, te = d.K < kk, d.K == kk
            mdl = Logit(cols, ridge=ridge).fit(d[tr], d.y[tr].to_numpy(), offset=d.m[tr].to_numpy())
            out[te] = mdl.predict(d[te], offset=d.m[te].to_numpy())
        return out
    return run


BASE = {"ml": (["v_form_margin3", "v_form_margin8", "v_form_win5", "v_season_margin", "rt_mov_120", "rt_mov_300"], 300),
        "spread": ([], 300),
        "totals": (["v_temp", "v_cold", "v_wind", "v_windy", "v_dome", "inj_sum_off", "inj_sum_def",
                    "rt_pts_total_120", "rt_pts_total_300", "total_line"], 1000)}
ADD = {"ml": [["press_net"], ["bad_net"]], "spread": [["press_net"], ["bad_net"]],
       "totals": [["press_sum"], ["bad_sum"]]}
for q, (cols, ridge) in BASE.items():
    d = B.question(f, q)
    pb = m_all(cols, ridge)(d)
    for add in ADD[q]:
        pn = m_all(cols + add, ridge)(d)
        x = d.assign(pb=pb, pn=pn)
        x = x[x.pb.notna() & x.pn.notna() & x[add[0]].notna()]
        x["diff"] = (B.ll(x.y.to_numpy(), x.pb.to_numpy()) - B.ll(x.y.to_numpy(), x.pn.to_numpy())) * 100
        parts = []
        for wn, s in (("2019-22", [2019, 2020, 2021, 2022]), ("2023 on", B.HOLD)):
            z = x[x.season.isin(s)]
            r = boot(z["diff"], z.K)
            up = int((z.groupby("season")["diff"].mean() > 0).sum())
            parts.append(f"{wn} {r['mean']:+.3f} (p {r['p_not_better']:.2f}, {up}/{z.season.nunique()}, n {len(z)})")
        print(f"RESULT {q:7s} + {add[0]:10s} " + "  ".join(parts), flush=True)
