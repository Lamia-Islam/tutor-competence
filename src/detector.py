"""Exploratory: can all signals together find misread learners? Eedi Part 2 classes, trained on 4 blocks, tested on the fifth.
Writes results/detector.json."""
import json, pickle
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import confirm_rating as cr, tutors
from data import K, ROOT, load
from replicate import auc, features, logit

d = load("eedi")[0]
g = d.groupby("user").correct
past, seen = g.cumcount(), g.cumsum() - d.correct
info = d[["user", "sk"]].assign(past=past, acc_past=np.log((seen + 1) / (past - seen + 1)))[~d.duplicated(["user", "sk"])]
COLS = ["z0", "early", "evidence", "confidence", "accuracy", "sk", "past", "acc_past", "rating", "n_rated"]
out = {}
for tutor in ("bkt", "pfa", "dkt"):
    F = []
    for fold in range(5):
        r = pickle.load(open(cr.RUNS / f"eedi_{tutor}_{fold}_0.pkl", "rb"))
        X, P, M = r["X"], r["P"], r["M"]
        f = r["meta"].reset_index(drop=True).assign(z0=logit(P[:, K]), **features(X, P, M))
        F.append(f[f.split == "new_school"])
    F = pd.concat(F).merge(info, on=["user", "sk"]).reset_index(drop=True)
    F["rating"] = F.rating.where(F.n_rated > 0)
    F["misfit"], F["over"] = F.future.abs() > 1.645, F.future < -1.645
    o = {}
    for y in ("misfit", "over"):
        s = np.zeros(len(F))
        for b in F.fold.unique():
            a = F.fold != b
            s[~a] = HistGradientBoostingClassifier(max_depth=4, learning_rate=.05, max_iter=200, random_state=0).fit(F[a][COLS], F[a][y]).predict_proba(F[~a][COLS])[:, 1]
        t = F[y].to_numpy(); ix = F.groupby("cls").indices; cl = list(ix); rng = np.random.default_rng(6)
        bs = [auc(t[q], s[q]) for q in (np.concatenate([ix[c] for c in rng.choice(cl, len(cl))]) for _ in range(300))]
        top = s >= np.quantile(s, .9)
        o[y] = dict(rate=round(float(t.mean()), 3), auroc=round(float(auc(t, s)), 3), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist(), rate_in_top_tenth=round(float(t[top].mean()), 3))
    out[tutor] = o; print(tutor, o, flush=True)
json.dump(out, open(ROOT / "results/detector.json", "w"), indent=1)
