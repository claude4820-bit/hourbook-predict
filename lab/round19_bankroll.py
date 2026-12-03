"""Bankroll check for the over/under default: replay its calls at the usual -110 price, in
kickoff order, with flat stakes and with small fractional-Kelly stakes. Then simulate seasons
at a few true win rates to show what normal bad luck looks like."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lab import bakeoff as B  # noqa: E402

PAY = 100 / 110  # win this much per unit staked at -110
TOT = ["v_temp", "v_cold", "v_wind", "v_windy", "v_dome", "inj_sum_off", "inj_sum_def",
       "rt_pts_total_120", "rt_pts_total_300", "total_line"]
f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
d = B.question(f, "totals")
d = d.assign(p=B.m_logit(TOT, ridge=1000, weekly=True)(d))
d = d[d.p.notna() & d.season.isin(B.TEST)].sort_values(["kickoff", "game_id"])
d["side_p"] = np.maximum(d.p, 1 - d.p)
d["won"] = np.where(d.p > 0.5, d.y == 1, d.y == 0)


def flat(b):
    pnl = np.where(b.won, PAY, -1.0)
    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.r_[0, cum])[1:]
    dd = peak - cum
    i = int(dd.argmax())
    run = best = 0
    for w in b.won:
        run = 0 if w else run + 1
        best = max(best, run)
    seas = pd.Series(pnl, index=b.season.to_numpy()).groupby(level=0).sum()
    return dict(bets=len(b), won=int(b.won.sum()), rate=b.won.mean(), units=cum[-1], roi=cum[-1] / len(b),
                max_dd=dd.max(), dd_end=str(b.kickoff.iloc[i])[:10], lose_run=best,
                red=int((seas < 0).sum()), seasons=len(seas), worst=(int(seas.idxmin()), seas.min()),
                best=(int(seas.idxmax()), seas.max()))


def kelly(b, frac, start=100.0):
    """Stakes set from the bankroll at the start of each week (games overlap)."""
    bank, peak, max_dd, by_season = start, start, 0.0, {}
    for k, wk in b.groupby("K", sort=True):
        f_star = np.clip((PAY * wk.side_p - (1 - wk.side_p)) / PAY, 0, None) * frac
        stakes = f_star * bank
        bank += float(np.sum(np.where(wk.won, stakes * PAY, -stakes)))
        s = int(wk.season.iloc[0])
        by_season.setdefault(s, [bank - float(np.sum(np.where(wk.won, stakes * PAY, -stakes))), bank])[1] = bank
        peak = max(peak, bank)
        max_dd = max(max_dd, 1 - bank / peak)
    red = sum(1 for a, z in by_season.values() if z < a)
    avg_stake = float((np.clip((PAY * b.side_p - (1 - b.side_p)) / PAY, 0, None) * frac).mean())
    return dict(final=bank, max_dd=max_dd, red=red, seasons=len(by_season), avg_stake=avg_stake)


for label, edge in (("confident (3+ points)", 0.03), ("2+ points", 0.02)):
    b = d[(d.p - 0.5).abs() >= edge]
    r = flat(b)
    print(f"FLAT {label}: {r['won']}/{r['bets']} = {r['rate']:.3f}, {r['units']:+.1f} units ({r['roi']:+.1%} a bet); "
          f"worst drawdown {r['max_dd']:.1f} units (bottom {r['dd_end']}); longest losing run {r['lose_run']}; "
          f"seasons in the red {r['red']}/{r['seasons']}; worst {r['worst'][0]} {r['worst'][1]:+.1f}, best {r['best'][0]} {r['best'][1]:+.1f}")
    for frac in (0.25, 0.5):
        k = kelly(b, frac)
        print(f"KELLY {frac:.2f} {label}: 100 -> {k['final']:.1f}; worst drawdown {k['max_dd']:.1%}; "
              f"seasons in the red {k['red']}/{k['seasons']}; average stake {k['avg_stake']:.2%} of bankroll")

rng = np.random.default_rng(7)
n_bets = int(round(len(d[(d.p - 0.5).abs() >= 0.03]) / d.season.nunique()))
for rate in (0.56, 0.55, 0.524):
    w = rng.random((100_000, n_bets)) < rate
    pnl = np.where(w, PAY, -1.0).cumsum(axis=1)
    red = (pnl[:, -1] < 0).mean()
    dd = (np.maximum.accumulate(np.c_[np.zeros(len(pnl)), pnl], axis=1)[:, 1:] - pnl).max(axis=1)
    runs = np.zeros(len(w), int); cur = np.zeros(len(w), int)
    for j in range(n_bets):
        cur = np.where(w[:, j], 0, cur + 1); runs = np.maximum(runs, cur)
    print(f"SIM {n_bets} confident bets a season, true win rate {rate:.1%}: season in the red {red:.0%}; "
          f"median worst drawdown {np.median(dd):.1f} units (1 in 10 seasons {np.quantile(dd, 0.9):.1f}); "
          f"a losing run of 5+ in {np.mean(runs >= 5):.0%} of seasons")

b = d[(d.p - 0.5).abs() >= 0.03].assign(u=lambda x: np.where(x.won, PAY, -1.0))
print("SEASONS", b.groupby("season").agg(bets=("u", "size"), won=("won", "sum"), units=("u", "sum")).round(1).T.to_string())
