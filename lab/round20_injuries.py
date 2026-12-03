"""Ninth round: can the injury data say more? Three refinements of the free injury report, each
tested against the shipped over/under model (and the who-wins setup) with the same weekly replay:
  1. Questionable players count a little (0.25), not zero.
  2. Questionable players who missed practice count more (0.5), others 0.15.
  3. Missing playing time split by position group (line, skill players, front seven, secondary).
Players' shares of playing time come from their previous 6 games, as live."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lab import bakeoff as B  # noqa: E402
from lab.round7_check import boot  # noqa: E402
from hbpredict.injuries import TEAMS, _norm  # noqa: E402

raw = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/lab")
inj = pd.read_csv(raw / "injuries_raw.csv.gz", low_memory=False)
sn = pd.read_csv(raw / "snaps_raw.csv.gz", low_memory=False)
sn = sn[sn.game_type == "REG"] if "game_type" in sn else sn
sn["team"] = sn.team.replace(TEAMS)
sn["key"] = sn.player.map(_norm)
sn["t"] = sn.season * 100 + sn.week
sn["off"] = pd.to_numeric(sn.offense_pct, errors="coerce").fillna(0.0)
sn["deff"] = pd.to_numeric(sn.defense_pct, errors="coerce").fillna(0.0)
sn = sn.sort_values("t")
iq = inj.copy()
iq["team"] = iq.team.replace(TEAMS)
iq["key"] = iq.full_name.map(_norm)
iq["t"] = iq.season * 100 + iq.week
st = iq.report_status.fillna("")
dnp = iq.practice_status.fillna("").str.startswith("Did Not")
iq["w_base"] = st.map({"Out": 1.0, "Doubtful": 0.75}).fillna(0.0)
iq["w_q"] = iq.w_base + np.where(st == "Questionable", 0.25, 0.0)
iq["w_qp"] = iq.w_base + np.where(st == "Questionable", np.where(dnp, 0.5, 0.15), 0.0)
iq = iq[iq.w_q > 0].copy()
# Each listed player's average share over his previous 6 games (up to two seasons back).
m = iq[["team", "key", "t"]].drop_duplicates().merge(sn[["team", "key", "t", "off", "deff"]].rename(columns={"t": "ts"}),
                                                     on=["team", "key"], how="left")
m = m[(m.ts < m.t) & (m.ts >= m.t - 200)].sort_values("ts").groupby(["team", "key", "t"]).tail(6)
share = m.groupby(["team", "key", "t"])[["off", "deff"]].mean().reset_index()
iq = iq.merge(share, on=["team", "key", "t"], how="left").fillna({"off": 0.0, "deff": 0.0})
pos = iq.position.fillna("").str.strip()
grp = np.select([pos.isin(["T", "G", "C", "OT", "OG", "OL"]), pos.isin(["WR", "TE", "RB", "FB"]),
                 pos.isin(["DE", "DT", "NT", "LB", "ILB", "OLB", "MLB", "DL"]), pos.isin(["CB", "S", "SS", "FS", "DB"])],
                ["ol", "skill", "front", "secondary"], "other")
isqb = pos.eq("QB")
rows = {}
for w in ("w_base", "w_q", "w_qp"):
    rows[f"qb_{w}"] = np.where(isqb, iq[w] * (iq.off >= 0.5), 0.0)
    rows[f"off_{w}"] = np.where(isqb, 0.0, iq[w] * iq.off)
    rows[f"def_{w}"] = iq[w] * iq.deff
for g, col in (("ol", "off"), ("skill", "off"), ("front", "deff"), ("secondary", "deff")):
    rows[f"{g}_w_base"] = np.where(grp == g, iq.w_base * iq[col], 0.0)
tw = pd.concat([iq[["season", "week", "team"]], pd.DataFrame(rows, index=iq.index)], axis=1)
tw = tw.groupby(["season", "week", "team"]).sum().reset_index()
vals = [c for c in tw.columns if c not in ("season", "week", "team")]

f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
for side in ("home", "away"):
    t = tw.rename(columns={"team": side} | {c: f"{side}_{c}" for c in vals})
    f = f.merge(t, on=["season", "week", side], how="left")
    has = f.season >= 2012
    for c in vals:
        f[f"{side}_{c}"] = f[f"{side}_{c}"].where(~has, f[f"{side}_{c}"].fillna(0.0))
f.index = range(len(f))
for w in ("w_base", "w_q", "w_qp"):
    f[f"sum_off_{w}"] = f[f"home_off_{w}"] + f[f"away_off_{w}"] + 3 * (f[f"home_qb_{w}"] + f[f"away_qb_{w}"])
    f[f"sum_def_{w}"] = f[f"home_def_{w}"] + f[f"away_def_{w}"]
    f[f"net_{w}"] = (f[f"away_off_{w}"] + f[f"away_def_{w}"] + 3 * f[f"away_qb_{w}"]) - \
                    (f[f"home_off_{w}"] + f[f"home_def_{w}"] + 3 * f[f"home_qb_{w}"])
for g in ("ol", "skill", "front", "secondary"):
    f[f"sum_{g}"] = f[f"home_{g}_w_base"] + f[f"away_{g}_w_base"]
f["sum_qb"] = 3 * (f.home_qb_w_base + f.away_qb_w_base)
print("check: rebuilt base vs shipped inj_sum_off, correlation",
      round(f[["sum_off_w_base", "inj_sum_off"]].dropna().corr().iloc[0, 1], 3), flush=True)

WX = ["v_temp", "v_cold", "v_wind", "v_windy", "v_dome", "rt_pts_total_120", "rt_pts_total_300", "total_line"]
ML = ["v_form_margin3", "v_form_margin8", "v_form_win5", "v_season_margin", "rt_mov_120", "rt_mov_300"]
TESTS = [("totals", "shipped injuries (rebuilt)", WX + ["sum_off_w_base", "sum_def_w_base"], WX + ["inj_sum_off", "inj_sum_def"], 1000),
         ("totals", "questionable count 0.25", WX + ["sum_off_w_q", "sum_def_w_q"], WX + ["sum_off_w_base", "sum_def_w_base"], 1000),
         ("totals", "questionable by practice", WX + ["sum_off_w_qp", "sum_def_w_qp"], WX + ["sum_off_w_base", "sum_def_w_base"], 1000),
         ("totals", "by position group", WX + ["sum_qb", "sum_ol", "sum_skill", "sum_front", "sum_secondary"],
          WX + ["sum_off_w_base", "sum_def_w_base"], 1000),
         ("ml", "injuries, shipped weights", ML + ["net_w_base"], ML, 300),
         ("ml", "injuries, questionable by practice", ML + ["net_w_qp"], ML, 300)]
cache = {}
for q, name, new, base, ridge in TESTS:
    d = B.question(f, q)
    key = (q, tuple(base))
    if key not in cache:
        cache[key] = B.m_logit(base, ridge=ridge, weekly=True)(d)
    pb, pn = cache[key], B.m_logit(new, ridge=ridge, weekly=True)(d)
    x = d.assign(pb=pb, pn=pn)
    x = x[x.pb.notna() & x.pn.notna()]
    x["diff"] = (B.ll(x.y.to_numpy(), x.pb.to_numpy()) - B.ll(x.y.to_numpy(), x.pn.to_numpy())) * 100
    parts = []
    for wn, s in (("2014-22", B.DEV), ("2023 on", B.HOLD)):
        z = x[x.season.isin(s)]
        r = boot(z["diff"], z.K)
        up = int((z.groupby("season")["diff"].mean() > 0).sum())
        parts.append(f"{wn} {r['mean']:+.3f} (p {r['p_not_better']:.2f}, {up}/{z.season.nunique()})")
    print(f"RESULT {q:6s} {name:36s} " + "  ".join(parts), flush=True)
