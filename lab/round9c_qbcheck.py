import pandas as pd, numpy as np
f = pd.read_pickle('/home/claude/hourbook-predict/lab/cache/frame.pkl')
dcs = []
for s in (2025, 2026):
    d = pd.read_csv(f'/home/claude/lab/dc/dc{s}.csv', usecols=['dt', 'team', 'player_name', 'gsis_id', 'pos_abb', 'pos_rank'])
    d = d[(d.pos_abb == 'QB') & (d.pos_rank == 1)].copy(); dcs.append(d)
dc = pd.concat(dcs)
dc['dt'] = pd.to_datetime(dc.dt, utc=True)
dc['team'] = dc.team.replace({'LAR': 'LA', 'WSH': 'WAS', 'JAC': 'JAX', 'LVR': 'LV'})
dc = dc.sort_values('dt')
g = f[(f.season >= 2025) & f.played].copy()
rows = []
for side in ('home', 'away'):
    q = pd.DataFrame({'game_id': g.game_id, 'team': g[side], 'cut': g.kickoff - pd.Timedelta(hours=3),
                      'actual': g[f'{side}_qb_id'], 'qb_new': g[f'{side}_qb_new'], 'season': g.season}).sort_values('cut')
    m = pd.merge_asof(q, dc[['dt', 'team', 'gsis_id', 'player_name']].rename(columns={'dt': 'cut_dc'}),
                      left_on='cut', right_on='cut_dc', by='team', direction='backward')
    m['side'] = side
    rows.append(m)
x = pd.concat(rows)
x['age_h'] = (x.cut - x.cut_dc).dt.total_seconds() / 3600 + 3
x['match'] = x.gsis_id == x.actual
print(len(x), 'have dc', x.gsis_id.notna().mean().round(3), 'match rate', x.match.mean().round(3), 'median age h', x.age_h.median().round(1))
print('starter changed:', int(x.qb_new.sum()), 'depth chart named the new starter beforehand:', round(float(x[x.qb_new == 1].match.mean()), 3))
print('no change: match', round(float(x[x.qb_new == 0].match.mean()), 3))
x['dc_new'] = np.nan
print(x[~x.match].head(15)[['game_id', 'team', 'player_name', 'gsis_id', 'actual', 'qb_new', 'age_h']].to_string())
x.to_csv('/home/claude/lab/dc/qb_check.csv', index=False)

# Pre-game proxy for "new starting QB": depth chart QB1 3h before kickoff differs from last game's
# starter, or last game's starter is Out/Doubtful on this week's final injury report.
inj = pd.read_csv('/home/claude/lab/injuries_raw.csv.gz', low_memory=False, usecols=['season', 'week', 'team', 'gsis_id', 'report_status'])
inj['team'] = inj.team.replace({'LAR': 'LA', 'WSH': 'WAS', 'JAC': 'JAX', 'LVR': 'LV', 'STL': 'LA', 'SD': 'LAC', 'OAK': 'LV'})
outs = set(zip(inj.season, inj.week, inj.team, inj.gsis_id)) if False else set(
    map(tuple, inj[inj.report_status.isin(['Out', 'Doubtful'])][['season', 'week', 'team', 'gsis_id']].itertuples(index=False)))
ff = f.sort_values('kickoff')
last, rec = {}, []
for r in ff.itertuples():
    for side in ('home', 'away'):
        t = getattr(r, side)
        rec.append({'game_id': r.game_id, 'side': side, 'last': last.get(t), 'week': r.week, 'season': r.season, 'team': t})
    if r.played:
        for side in ('home', 'away'):
            q = getattr(r, f'{side}_qb_id')
            if isinstance(q, str):
                last[getattr(r, side)] = q
L = pd.DataFrame(rec)
x = x.merge(L[['game_id', 'side', 'last', 'week']], on=['game_id', 'side'])
x['p1'] = [(s, w, t, l) in outs for s, w, t, l in zip(x.season, x.week, x.team, x['last'])]
x['p2'] = x.gsis_id.notna() & x['last'].notna() & (x.gsis_id != x['last'])
x['proxy'] = x.p1 | x.p2
for c in ('p1', 'p2', 'proxy'):
    tp = int((x[c] & (x.qb_new == 1)).sum()); fp = int((x[c] & (x.qb_new == 0)).sum())
    print(f"{c}: flagged {int(x[c].sum())}, right {tp} (precision {tp / max(1, x[c].sum()):.2f}), caught {tp}/{int(x.qb_new.sum())} changes (recall {tp / max(1, x.qb_new.sum()):.2f}), false {fp}")
x['dc_out'] = [(s, w, t, q) in outs for s, w, t, q in zip(x.season, x.week, x.team, x.gsis_id)]
x['p2b'] = x.p2 & ~x.dc_out
x['proxy2'] = x.p1 | x.p2b
for c in ('p2b', 'proxy2'):
    tp = int((x[c] & (x.qb_new == 1)).sum()); fp = int((x[c] & (x.qb_new == 0)).sum())
    print(f"{c}: flagged {int(x[c].sum())}, right {tp} (precision {tp / max(1, x[c].sum()):.2f}), caught {tp}/{int(x.qb_new.sum())} (recall {tp / max(1, x.qb_new.sum()):.2f}), false {fp}")
x.to_csv('/home/claude/lab/dc/qb_check.csv', index=False)
