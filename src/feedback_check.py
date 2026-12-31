"""Exploratory, after Part 7 was run: why does the unseen next result differ between groups?

If confidence follows a run of seen results, and that run predicts the next result, the placebo slope should shrink once the
earlier results are held constant. python src/feedback_check.py <folder>    -> results/feedback_check.json
"""
import json, sys
import numpy as np, pandas as pd
import feedback as fb


def person(t, n=10):
    y, c, run = (t[k].to_numpy(float) for k in ("y", "c", "run"))
    def lag(v, m):
        o = np.full(len(v), np.nan)
        if m > 0: o[m:] = np.where(run[m:] == run[:-m], v[:-m], np.nan)
        else: o[:m] = np.where(run[:m] == run[-m:], v[-m:], np.nan)
        return o
    P = [lag(y, k) for k in range(1, n + 1)]; N = [lag(y, -k) for k in range(1, 6)]; base = [y, np.linspace(-.5, .5, len(t)), np.ones(len(t))]
    def ols(cols):
        X = np.column_stack(cols); k = np.isfinite(X).all(1) & np.isfinite(c) & np.isfinite(np.column_stack(P)).all(1)
        return np.linalg.lstsq(X[k], c[k], rcond=None)[0] if k.sum() >= fb.MIN else np.full(X.shape[1], np.nan)
    j = ols(P + N + base)
    return dict(next_alone=ols([N[0]] + base)[0], next_given_past10=ols([N[0]] + P + base)[0], joint_past1=j[0], joint_past5=j[:5].sum(), joint_next5=j[n:n + 5].sum(), joint_gap5=j[:5].sum() - j[n:n + 5].sum())


out = {}
for name in ("Haddara_2022_Expt1", "Haddara_2022_Expt2", "Kantner_2010", "Siedlecka_2019"):
    d = fb.read(sys.argv[1], name)
    if name.endswith("Expt1"): d = d[d.run == 1]
    p = pd.DataFrame([dict(s=s, fb=f, **person(t)) for (s, f), t in d.groupby(["s", "fb"], sort=False)]); out[name] = {}
    for k in p.columns[2:]:
        rng = np.random.default_rng(9)
        if name.startswith("Sied"): q = p.pivot(index="s", columns="fb", values=k); v = np.nanmean((q[1] - q[0]).to_numpy()[fb.draws(len(q), rng)], 1)
        else: a, b = (p[p.fb == g][k].to_numpy() for g in (1, 0)); v = np.nanmean(a[fb.draws(len(a), rng)], 1) - np.nanmean(b[fb.draws(len(b), rng)], 1)
        out[name][k] = fb.ci(v)
    print(name, {k: [round(x, 3) for x in v] for k, v in out[name].items()})
(fb.ROOT / "results/feedback_check.json").write_text(json.dumps(dict(note="exploratory; feedback minus no feedback", **out), indent=1))
