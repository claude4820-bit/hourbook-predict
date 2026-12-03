"""Round 1: families of evidence, each as a market-anchored nudge, plus trees and ratings alone."""
import json, sys, time
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab import bakeoff as B  # noqa: E402

f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
SIDE = ("ml", "spread")
ALL = ("ml", "spread", "totals")
TOT = ("totals",)
fam = {
    "elo": ["v_elo", "v_elo_vs_line"],
    "form": ["v_form_margin3", "v_form_margin8", "v_form_win5", "v_season_margin", "v_offense5", "v_defense5", "v_streak"],
    "vs_line": ["v_ats_form8", "v_beat_line5"],
    "mov_ratings": ["rt_mov_120", "rt_mov_300", "spread_line"],
    "pts_ratings": ["rt_pts_margin_120", "rt_pts_margin_300", "spread_line"],
    "epa_ratings": ["rt_epa_120", "rt_epa_300", "rt_succ_120", "spread_line"],
    "epa_recent": ["epa_net_h8", "succ_net_h8", "epa_pass_net_h8", "epa_rush_net_h8", "epa_net_h4", "epa_net_h16", "spread_line"],
    "epa_neutral": ["epa_neutral_net_h8", "epa_early_net_h8", "to_net_h8", "spread_line"],
    "injuries": ["inj_qb", "inj_off", "inj_def"],
    "qb": ["v_qb_change", "v_qb_experience", "v_coach_tenure"],
    "schedule": ["v_rest", "v_home_off_bye", "v_away_off_bye", "v_short_week", "v_division", "v_late_season", "v_primetime", "v_playoff"],
    "venue": ["v_home_field", "v_travel", "v_west_early", "v_altitude", "v_dome", "v_grass"],
    "weather_side": ["v_temp", "v_cold", "v_wind", "v_rain"],
    "h2h": ["v_h2h_wins", "v_h2h_margin", "v_h2h_cover"],
    "referee": ["v_ref_home", "v_ref_team"],
}
tfam = {
    "t_scoring": ["v_scoring_vs_total", "v_over_rate8", "v_total_beat5", "v_offense_sum5", "v_defense_sum5"],
    "t_pts_ratings": ["rt_pts_total_120", "rt_pts_total_300", "total_line"],
    "t_epa": ["epa_sum_h8", "succ_sum_h8", "plays_sum_h8", "pass_rate_sum_h8", "rt_epa_sum_120", "rt_epa_sum_300", "epa_sum_h4", "epa_sum_h16", "total_line"],
    "t_weather": ["v_temp", "v_cold", "v_wind", "v_windy", "v_rain", "v_dome"],
    "t_injuries": ["inj_sum_off", "inj_sum_def"],
    "t_referee": ["v_ref_total"],
    "t_schedule": ["v_division", "v_late_season", "v_primetime", "v_playoff", "v_short_week"],
}
new_side = sorted(set(fam["mov_ratings"] + fam["pts_ratings"] + fam["epa_ratings"] + fam["epa_recent"] + fam["epa_neutral"] + fam["injuries"]))
old_side = sorted(set(sum([fam[k] for k in ("elo", "form", "vs_line", "qb", "schedule", "venue", "weather_side", "h2h", "referee")], [])))
new_tot = sorted(set(tfam["t_pts_ratings"] + tfam["t_epa"] + tfam["t_injuries"]))
old_tot = sorted(set(tfam["t_scoring"] + tfam["t_weather"] + tfam["t_referee"] + tfam["t_schedule"]))

M = {"market": (ALL, lambda d: B.sig(d.m))}
for k, cols in fam.items():
    M[k] = (SIDE, B.m_logit(cols))
for k, cols in tfam.items():
    M[k] = (TOT, B.m_logit(cols))
M["old_all"] = (SIDE, B.m_logit(old_side, ridge=60))
M["new_all"] = (SIDE, B.m_logit(new_side, ridge=60))
M["kitchen"] = (SIDE, B.m_logit(old_side + new_side, ridge=100))
M["t_old_all"] = (TOT, B.m_logit(old_tot, ridge=60))
M["t_new_all"] = (TOT, B.m_logit(new_tot, ridge=60))
M["t_kitchen"] = (TOT, B.m_logit(old_tot + new_tot, ridge=100))
M["gbm_market_feature"] = (SIDE, B.m_gbm(old_side + new_side))
M["gbm_nudge"] = (SIDE, B.m_gbm_nudge(old_side + new_side))
M["t_gbm_nudge"] = (TOT, B.m_gbm_nudge(old_tot + new_tot))
M["elo_alone"] = (("ml",), B.m_alone("v_elo"))
M["mov_alone"] = (("ml",), B.m_alone("rt_mov_120"))
M["epa_alone"] = (("ml",), B.m_alone("rt_epa_120"))

t0 = time.time()
res = B.run_all(f, M)
(ROOT / "lab/cache").mkdir(exist_ok=True)
json.dump(res, open(ROOT / "lab/cache/round1.json", "w"), indent=1)
print(f"done in {time.time()-t0:.0f}s")
