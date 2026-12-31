"""Exploratory robustness checks for Part 8, added after its test: is the drift a shared calendar trend, scale experience or selective rating?

python src/timescales_check.py     -> results/timescales_check.json
"""
import json
import numpy as np, pandas as pd
import timescales as t
from data import ROOT

ref = t.load("used"); out = {}
for part, files in (("used", ["", "_rest"]), ("outside", ["_outside"])):
    f = ref if part == "used" else t.load("outside"); e, _ = t.clean(ref, f, part == "used")
    n = sum(pd.read_csv(ROOT / f"data/raw/eedi{x}.csv", usecols=["user"]).user.value_counts() for x in files) if len(files) == 1 else pd.concat([pd.read_csv(ROOT / f"data/raw/eedi{x}.csv", usecols=["user"]) for x in files]).user.value_counts()
    share = f.user.map(f.groupby("user").size() / n)
    month = pd.to_datetime(f.minute, unit="us").dt.to_period("M").astype(str)
    X = pd.get_dummies(month).astype(float).assign(exp=np.log1p(f.n_rated), hour_none=0.0).drop(columns="hour_none").to_numpy()
    e2 = e - X @ np.linalg.lstsq(X, e, rcond=None)[0]
    r = dict(main=t.components(f, e, None), month_and_experience_removed=t.components(f, e2, None))
    for lab, k in (("rate_at_least_half", share >= .5),):
        g = f[k].reset_index(drop=True); r[lab] = t.components(g, e[k.to_numpy()], None)
    out[part] = {a: dict(learners=b["learners"], **{q: b["share"][q] for q in ("trait", "drift", "carry_over")}) for a, b in r.items()}
    for a, b in out[part].items(): print(part, a, b["learners"], {q: [round(x, 1) for x in b[q]] for q in ("trait", "drift", "carry_over")})
(ROOT / "results/timescales_check.json").write_text(json.dumps(dict(note="exploratory; % of total rating variance", **out), indent=1))
