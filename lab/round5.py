"""Round 5 (phase 3): which data adds real signal. Start from each question's best model, then
drop each source it uses and add each source it doesn't, one at a time. Every change is
scored game for game against the base model, with its standard error, in both windows."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab import bakeoff as B  # noqa: E402

f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
G = {  # data sources, grouped as they'd be pulled
    "form (recent results)": ["v_form_margin3", "v_form_margin8", "v_form_win5", "v_season_margin", "v_offense5", "v_defense5", "v_streak"],
    "margin ratings": ["rt_mov_120", "rt_mov_300", "spread_line"],
    "points ratings (side)": ["rt_pts_margin_120", "rt_pts_margin_300"],
    "play-by-play ratings": ["rt_epa_120", "rt_epa_300", "rt_succ_120"],
    "play-by-play recent": ["epa_net_h8", "succ_net_h8", "epa_pass_net_h8", "epa_rush_net_h8", "to_net_h8"],
    "play-by-play neutral/early": ["epa_neutral_net_h8", "epa_early_net_h8"],
    "injuries": ["inj_qb", "inj_off", "inj_def"],
    "quarterback": ["v_qb_change", "v_qb_experience", "v_qb_new_any"],
    "rest and schedule": ["v_rest", "v_short_week", "v_home_off_bye", "v_away_off_bye", "v_primetime", "v_late_season", "v_division"],
    "travel": ["v_travel", "v_west_early", "v_altitude"],
    "weather (side)": ["v_temp", "v_cold", "v_wind", "v_rain", "v_dome"],
    "venue": ["v_home_field", "v_grass"],
    "Elo": ["v_elo_vs_line"],
    "against the line": ["v_beat_line5", "v_ats_form8"],
    "head to head": ["v_h2h_margin", "v_h2h_wins"],
    "referee": ["v_ref_home"],
    "coach": ["v_coach_tenure"],
}
T = {
    "weather": ["v_temp", "v_cold", "v_wind", "v_windy", "v_rain", "v_dome"],
    "injuries": ["inj_sum_off", "inj_sum_def"],
    "points ratings": ["rt_pts_total_120", "rt_pts_total_300", "total_line"],
    "play-by-play ratings": ["rt_epa_sum_120", "rt_epa_sum_300"],
    "play-by-play recent": ["epa_sum_h8", "succ_sum_h8"],
    "pace": ["plays_sum_h8", "pass_rate_sum_h8"],
    "recent scoring": ["v_offense_sum5", "v_defense_sum5", "v_scoring_vs_total"],
    "over/under record": ["v_over_rate8", "v_total_beat5"],
    "rest and schedule": ["v_rest", "v_short_week", "v_primetime", "v_late_season", "v_division"],
    "travel": ["v_travel", "v_altitude"],
    "venue": ["v_grass"],
    "referee": ["v_ref_total"],
    "head to head": ["v_h2h_total"],
    "quarterback": ["v_qb_change", "v_qb_new_any"],
}
PLAN = {"ml": (["form (recent results)", "margin ratings"], G, 300),
        "totals": (["weather", "injuries", "points ratings"], T, 1000),
        "spread": ([], G, 1000)}


def paired(d, a, b, seasons):
    t = d[d.season.isin(seasons) & a.notna() & b.notna()]
    x = B.ll(t.y.to_numpy(), a[t.index].to_numpy()) - B.ll(t.y.to_numpy(), b[t.index].to_numpy())
    per = pd.Series(x, index=t.index).groupby(t.season).mean()
    return {"gain": float(x.mean() * 100), "se": float(x.std(ddof=1) / np.sqrt(len(x)) * 100),
            "seasons_up": int((per > 0).sum()), "seasons": int(len(per)), "n": int(len(x))}


res = {}
for q, (base, groups, ridge) in PLAN.items():
    d = B.question(f, q)
    cols = lambda names: [c for n in names for c in groups[n]]
    pb = B.m_logit(cols(base), ridge=ridge)(d) if base else pd.Series(B.sig(d.m.to_numpy()), index=d.index)
    res[q] = {"base": {"uses": base, "dev": B.score(d, pb, B.DEV), "hold": B.score(d, pb, B.HOLD)}}
    print(f"\n{q}: base {base} dev {res[q]['base']['dev']['gain']:+.2f} hold {res[q]['base']['hold']['gain']:+.2f}", flush=True)
    for n in groups:
        names = [b for b in base if b != n] if n in base else base + [n]
        if not names:
            pv = pd.Series(B.sig(d.m.to_numpy()), index=d.index)
        else:
            pv = B.m_logit(cols(names), ridge=ridge)(d)
        r = {"change": ("drop " if n in base else "add ") + n, "dev": paired(d, pb, pv, B.DEV), "hold": paired(d, pb, pv, B.HOLD)}
        # positive = the change helps (lower log loss than the base)
        res[q][n] = r
        print(f"  {r['change']:34s} dev {r['dev']['gain']:+.3f}±{r['dev']['se']:.3f} ({r['dev']['seasons_up']}/{r['dev']['seasons']})  "
              f"hold {r['hold']['gain']:+.3f}±{r['hold']['se']:.3f} ({r['hold']['seasons_up']}/{r['hold']['seasons']})", flush=True)
json.dump(res, open(ROOT / "lab/cache/round5.json", "w"), indent=1)
