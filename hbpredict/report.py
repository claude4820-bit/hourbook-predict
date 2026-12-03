"""Writes reports/BACKTEST.md: the backtest in plain words and small tables."""
from __future__ import annotations

from . import variables as V


def pct(x):
    return "–" if x is None else f"{x * 100:.1f}%"


def write(summary: dict) -> str:
    m = summary["meta"]
    b = summary["bets"]
    ml = b["moneyline"]["models"]
    L = []
    L.append("# Backtest: Hourbook football model\n")
    L.append(f"Data through {m['data_through']}. Variables version `{m['variables_version']}` "
             f"({m['variables_total']} variables in hbpredict/variables.py). Generated {m['generated']}.\n")
    L.append("How it was tested: variables were chosen on the "
             f"{m['screen_seasons'][0]}-{m['screen_seasons'][1]} seasons only. Then, from {m['test_from']} week 1 "
             f"to {m['test_through']}, the model was refit every week on games played before that week and "
             "predicted that week's games. Nothing from the test weeks was used to build it.\n")

    L.append("## Moneyline (who wins)\n")
    L.append("| Model | Games | Picked winner | Brier (lower is better) | Log loss (lower is better) |")
    L.append("|---|---|---|---|---|")
    names = {"ai": "AI (line + kept variables)", "line_raw": "Betting line alone", "line": "Betting line, recalibrated",
             "elo": "Elo ratings alone", "ai_without_line": "AI without the line", "home_field": "Always the home team"}
    for k in ("ai", "line_raw", "line", "elo", "ai_without_line", "home_field"):
        s = ml[k]
        L.append(f"| {names[k]} | {s['n']} | {pct(s['acc'])} | {s['brier']:.4f} | {s['logloss']:.4f} |")
    av = summary.get("ai_vs_line")
    if av:
        L.append(f"\nAI vs the line: saves {av['logloss_saved_per_game']:.4f} log loss per game "
                 f"(90% range {av['range_90'][0]:.4f} to {av['range_90'][1]:.4f}; better in "
                 f"{av['share_of_resamples_better'] * 100:.0f}% of resampled seasons).\n")
    L.append("Kept variables: " + ", ".join(b["moneyline"]["selected_labels"]) + "\n")
    L.append("How sure vs how often right (AI):\n")
    L.append("| AI's chance for its pick | Games | Expected | Actually right |")
    L.append("|---|---|---|---|")
    for r in b["moneyline"]["ai_bands"]:
        L.append(f"| {r['band']} | {r['n']} | {pct(r['expected'])} | {pct(r['hit'])} |")

    be = summary["breakeven"]
    L.append(f"\n## Spread, totals and team-total props\n")
    L.append(f"These are close to coin flips by design. Breaking even needs {pct(be['at_-110'])} at the usual -110 price, "
             f"and {pct(be['hourbook_-140'])} at Hourbook's -140.\n")
    L.append("| Bet | Kept variables | All picks | Picks at 55%+ | Picks at 60%+ |")
    L.append("|---|---|---|---|---|")
    for k in ("spread", "totals", "props"):
        x = b[k]
        def rec(r):
            return "–" if not r["n"] else f"{r['won']}-{r['lost']} ({pct(r['hit'])})"
        kept = ", ".join(x["selected_labels"]) or "none"
        L.append(f"| {x['label']} | {kept} | {rec(x['ai_picks'])} | {rec(x['ai_picks_55'])} | {rec(x['ai_picks_60'])} |")

    L.append("\n## Parlays (each week, the AI's most confident moneyline picks)\n")
    for legs in (2, 3):
        p = summary[f"parlay_{legs}"]
        L.append(f"- {legs} legs: hit {p['hit']} of {p['weeks']} weeks. The AI expected {p['expected_model']}, the line expected {p['expected_market']}.")

    L.append("\n## Which variables helped (moneyline, added one at a time to the line)\n")
    L.append("Gain is log loss saved per 1,000 games on the 2015-2022 seasons; above 0.3 counts as helping.\n")
    L.append("| Variable | Gain | Seasons it helped (of 8) | Kept |")
    L.append("|---|---|---|---|")
    for r in summary["screens"]["moneyline"]["single"]:
        L.append(f"| {r['label']} | {r['gain_x1000']:+.2f} | {r['seasons_helped']} | {'yes' if r['kept'] else ''} |")
    for k in ("spread", "totals", "props"):
        top = summary["screens"][k]["single"][:5]
        L.append(f"\nTop 5 for {b[k]['label'].lower()}: " + "; ".join(f"{r['label']} {r['gain_x1000']:+.2f}" for r in top))
    L.append("")
    return "\n".join(L)
