"""The school data (Part 8) with the package: agreement with the earlier independent code, and does subtracting the usual rating help?

python confparts/study/eedi.py     (needs the caches in data/runs, see src/timescales.py)     -> study/eedi.json
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE.parent / "src"), str(HERE.parents[1] / "src")]
import timescales as t
from confparts import DAYS, decompose, reading

ref, f = t.load("used"), t.load("outside"); e, _ = t.clean(ref, f, False); f = f.assign(e=e, day=f.minute / 8.64e10)
r = decompose(f, "user", "rating", "day", residual="e", context="skill", cluster="unit", scale=DAYS); print(r)
old = json.loads((HERE.parents[1] / "results/timescales.json").read_text())["components"]["share"]; print(old)
g = f[f.groupby("user").rating.transform("size") >= 20]; a = reading(g, "user", "rating", "correct"); m = g.groupby("user")[["rating", "correct"]].mean(); print(a, m.rating.corr(m.correct), m.correct.std())
(HERE / "eedi.json").write_text(json.dumps(dict(shares=r.shares.round(4).to_dict("index"), people=r.n_people, reading=a.round(5).to_dict("index"), reading_people=int(g.user.nunique()), r_level_accuracy=float(m.rating.corr(m.correct))), indent=1))
