"""Round 4: finalists refit every week (as they'd run live), compared game for game with the
current brain on the holdout seasons, plus how their confident picks would have paid."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hbpredict import brain, experts as E  # noqa: E402
from lab import bakeoff as B  # noqa: E402

f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
FORM = ["v_form_margin3", "v_form_margin8", "v_form_win5", "v_season_margin", "v_offense5", "v_defense5", "v_streak"]
MOV = ["rt_mov_120", "rt_mov_300", "spread_line"]
INJ = ["inj_qb", "inj_off", "inj_def"]
TW = ["v_temp", "v_cold", "v_wind", "v_windy", "v_rain", "v_dome"]
TI = ["inj_sum_off", "inj_sum_def"]
TP = ["rt_pts_total_120", "rt_pts_total_300", "total_line"]
FIN = {
    "ml": {"form+ratings (season refit)": B.m_logit(FORM + MOV, ridge=300),
           "form+ratings (weekly refit)": B.m_logit(FORM + MOV, ridge=300, weekly=True),
           "form (weekly refit)": B.m_logit(FORM, ridge=300, weekly=True),
           "form+ratings+injuries (weekly)": B.m_logit(FORM + MOV + INJ, ridge=1000, weekly=True)},
    "totals": {"weather+injuries+ratings (season)": B.m_logit(TW + TI + TP, ridge=1000),
               "weather+injuries+ratings (weekly)": B.m_logit(TW + TI + TP, ridge=1000, weekly=True),
               "weather+injuries (weekly)": B.m_logit(TW + TI, ridge=1000, weekly=True)},
}
# Current live brain's own replay (2023 on, with the Everything model) from the study's reports.
cur = pd.read_csv(ROOT / "reports/replay.csv.gz")
QN = {"ml": "moneyline", "spread": "spread", "totals": "totals"}
odds = f.set_index("game_id")[["home_moneyline", "away_moneyline"]]


def payout(ml):
    ml = np.asarray(ml, float)
    return np.where(ml > 0, ml / 100, 100 / np.abs(ml))


def confident_record(d, p, seasons, q, edge=0.03):
    t = d[d.season.isin(seasons) & p.notna()]
    pp, mk = p[t.index].to_numpy(), B.sig(t.m.to_numpy())
    pick_home = pp > mk
    c = np.abs(pp - mk) >= edge
    y = t.y.to_numpy()
    won = np.where(pick_home, y == 1, y == 0)
    if q == "ml":
        o = odds.reindex(t.game_id)
        pay = np.where(pick_home, payout(o.home_moneyline), payout(o.away_moneyline))
    else:
        pay = np.full(len(t), 100 / 110)
    prof = np.where(won, pay, -1.0)
    return {"n": int(c.sum()), "won": int(won[c].sum()), "roi": float(prof[c].mean()) if c.any() else None,
            "all_edges_roi": float(prof[np.abs(pp - mk) > 0.005].mean())}


res = {}
for q, ms in FIN.items():
    d = B.question(f, q)
    c = cur[cur.question == QN[q]].set_index("game_id")
    res[q] = {}
    for name, fn in ms.items():
        p = fn(d)
        r = {"dev": B.score(d, p, B.DEV), "hold": B.score(d, p, B.HOLD),
             "conf_dev": confident_record(d, p, B.DEV, q), "conf_hold": confident_record(d, p, B.HOLD, q)}
        # Game-for-game against the live brain on the holdout games both cover.
        h = d[d.season.isin(B.HOLD) & p.notna()]
        both = h[h.game_id.isin(c.index)]
        pb = c.loc[both.game_id, "brain"].astype(float).to_numpy()
        pn = p[both.index].to_numpy()
        diff = B.ll(both.y.to_numpy(), pb) - B.ll(both.y.to_numpy(), pn)
        r["vs_current_brain"] = {"n": int(len(both)), "gain": float(diff.mean() * 100), "se": float(diff.std(ddof=1) / np.sqrt(len(both)) * 100)}
        res[q][name] = r
        print(f"{q:6s} {name:34s} dev {r['dev']['gain']:+.2f}±{r['dev']['se']:.2f} ({r['dev']['seasons_up']}/{r['dev']['seasons']}) "
              f"hold {r['hold']['gain']:+.2f}±{r['hold']['se']:.2f} | vs live brain {r['vs_current_brain']['gain']:+.2f}±{r['vs_current_brain']['se']:.2f} "
              f"| conf dev {r['conf_dev']['won']}/{r['conf_dev']['n']} roi {r['conf_dev']['roi'] or 0:+.3f} "
              f"hold {r['conf_hold']['won']}/{r['conf_hold']['n']} roi {r['conf_hold']['roi'] or 0:+.3f}", flush=True)
    # The live brain itself on the same scale.
    h = d[d.season.isin(B.HOLD) & d.game_id.isin(c.index)]
    pb = pd.Series(c.loc[h.game_id, "brain"].astype(float).to_numpy(), index=h.index)
    r = {"hold": B.score(d, pb, B.HOLD), "conf_hold": confident_record(d, pb, B.HOLD, q)}
    res[q]["live brain (current)"] = r
    print(f"{q:6s} {'live brain (current)':34s} hold {r['hold']['gain']:+.2f}±{r['hold']['se']:.2f} "
          f"conf hold {r['conf_hold']['won']}/{r['conf_hold']['n']} roi {r['conf_hold']['roi'] or 0:+.3f}", flush=True)

# Spread from the moneyline model: turn its shift in win chance into points, then into a cover chance.
d_ml = B.question(f, "ml")
p_ml = B.m_logit(FORM + MOV, ridge=300, weekly=True)(d_ml)
shift = pd.Series((norm.ppf(np.clip(p_ml, 1e-3, 1 - 1e-3)) - norm.ppf(np.clip(B.sig(d_ml.m), 1e-3, 1 - 1e-3))) * 13.5, index=d_ml.index)
d_sp = B.question(f, "spread")
sh = pd.Series(shift.reindex(d_sp.index).to_numpy(), index=d_sp.index)
p_sp = pd.Series(norm.cdf(sh / 13.5), index=d_sp.index).where(sh.notna())
r = {"dev": B.score(d_sp, p_sp, B.DEV), "hold": B.score(d_sp, p_sp, B.HOLD),
     "conf_hold": confident_record(d_sp, p_sp, B.HOLD, "spread", edge=0.02)}
res["spread"] = {"from the moneyline model": r}
c = cur[cur.question == "spread"].set_index("game_id")
h = d_sp[d_sp.season.isin(B.HOLD) & d_sp.game_id.isin(c.index)]
pb = pd.Series(c.loc[h.game_id, "brain"].astype(float).to_numpy(), index=h.index)
res["spread"]["live brain (current)"] = {"hold": B.score(d_sp, pb, B.HOLD)}
print(f"spread from-ml dev {r['dev']['gain']:+.2f}±{r['dev']['se']:.2f} hold {r['hold']['gain']:+.2f}±{r['hold']['se']:.2f} "
      f"acc {r['hold']['acc']:.3f} | live brain hold {res['spread']['live brain (current)']['hold']['gain']:+.2f}")
json.dump(res, open(ROOT / "lab/cache/round4.json", "w"), indent=1)
