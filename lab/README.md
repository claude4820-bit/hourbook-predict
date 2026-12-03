# lab: the overnight bake-off

Code behind `reports/METHODS.md`. Not part of the live run; it needs `scipy` on top of
`requirements.txt`, plus `pyarrow` for the play-by-play pull.

```
export LAB_DATA=../lab-data          # where the pulled data goes (not committed)
python lab/scripts/pull_pbp.py       # play-by-play 2006 on, summed per team and game
python lab/scripts/pull_injuries.py  # injury reports and snap counts 2012 on
python -m lab.build                  # one frame of every game and feature -> lab/cache/frame.pkl
python -m lab.round1                 # ... round2-5, round6_weather, round7_check, round7b_vs_current
```

- `bakeoff.py`: the honest replay and scoring (2014-2022 to choose, 2023 on to judge).
- `features.py`: play-by-play form, weekly opponent-adjusted ratings, injury cost.
- `round1.py`-`round5.py`: methods, tuning, brains, finalists, data sources.
- `round6_weather.py`: the totals edge using only weather known at kickoff.
- `round7_check.py`, `round7b_vs_current.py`: chance checks against the line and the brain.
