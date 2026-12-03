"""The new-QB variables with the real pre-game guess (2025-26 only, where daily depth charts exist):
each week the model is fit on earlier games with the real starters (as it would be live) and
called with the guess made 3 hours before kickoff (lab/round9c_qbcheck.py writes the guess)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab import bakeoff as B  # noqa: E402
from lab.round7_check import boot  # noqa: E402
from hbpredict.model import Logit  # noqa: E402

f = pd.read_pickle(ROOT / "lab/cache/frame.pkl")
d = B.question(f, "totals")
q = pd.read_csv(Path(sys.argv[1]) if len(sys.argv) > 1 else "/home/claude/lab/dc/qb_check.csv")
g = q.pivot_table(index="game_id", columns="side", values="proxy2", aggfunc="first").astype(float)
BASE = ["v_temp", "v_cold", "v_wind", "v_windy", "v_dome", "inj_sum_off", "inj_sum_def",
        "rt_pts_total_120", "rt_pts_total_300", "total_line"]
QB = ["v_qb_change", "v_qb_new_any"]
rows = []
for k in sorted(d.K[d.season.ge(2025)].unique()):
    tr, te = d[d.K < k], d[d.K == k].copy()
    te = te[te.game_id.isin(g.index)]
    if te.empty:
        continue
    mb = Logit(BASE, ridge=1000).fit(tr, tr.y.to_numpy())
    mq = Logit(BASE + QB, ridge=1000).fit(tr, tr.y.to_numpy())
    guess = te.copy()
    hg, ag = g.reindex(te.game_id)["home"].to_numpy(), g.reindex(te.game_id)["away"].to_numpy()
    guess["v_qb_new_any"], guess["v_qb_change"] = hg + ag, ag - hg
    rows.append(pd.DataFrame({"K": te.K, "season": te.season, "y": te.y, "base": mb.predict(te),
                              "real": mq.predict(te), "guess": mq.predict(guess)}))
r = pd.concat(rows)
for c in ("real", "guess"):
    diff = (B.ll(r.y.to_numpy(), r.base.to_numpy()) - B.ll(r.y.to_numpy(), r[c].to_numpy())) * 100
    b = boot(pd.Series(diff, index=r.index), r.K)
    print(f"2025-26, {c} starter vs no QB variable: {b['mean']:+.3f} (90% {b['lo90']:+.3f}..{b['hi90']:+.3f}) "
          f"p={b['p_not_better']:.3f} n={b['n']} by season {pd.Series(diff).groupby(r.season.to_numpy()).mean().round(3).to_dict()}")
