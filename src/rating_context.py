"""Exploratory: does the learner's rating still add anything once the stronger correction of Part 5 is in place?

Same learners as Part 3 (new classes, at least 3 of the first 5 answers rated); weights from the Part 2 classes.
python src/rating_context.py <bkt|pfa|dkt>, then without arguments to write results/rating_context.json.
"""
import json, pickle, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import context as c, stronger as s, tutors
from data import ROOT, K, load


def main(tutor):
    D = load("eedi", True); old, skills = D[0], D[1]
    e = pd.read_csv(ROOT / "data/raw/eedi_rest.csv", usecols=["user", "skill", "correct", "rating", "question", "cls"])
    e["item"] = np.arange(len(e)) + 10 ** 9
    r0 = pickle.load(open(s.RUNS / f"rest_{tutor}_0.pkl", "rb")); users = set(r0["meta"].user)
    e = e[e.user.isin(users)].reset_index(drop=True); k = e.skill.isin(skills).to_numpy()
    d = e[k].assign(sk=e.skill[k].map({x: i for i, x in enumerate(skills)}), row=np.flatnonzero(k)).reset_index(drop=True)
    info = c.per_row(pd.concat([D[3], e], ignore_index=True), c.rates(pd.concat([D[3], e], ignore_index=True), set(old.user))).iloc[len(D[3]):].reset_index(drop=True)
    m, I, M = tutors.table(d, users)
    Q = []
    for seed in s.seeds(tutor):
        A = []
        for f, (_, T, me) in enumerate(s.held_out("eedi", tutor, seed, D)):
            A.append(T.assign(rating=np.where(me.n_rated >= 3, me.rating, np.nan)[T.i], i=T.i + f * 10 ** 6))
        A = pd.concat(A, ignore_index=True); mod = c.fit(A); A = c.apply(A, mod); A = A[A.rating.notna()]
        r = pickle.load(open(s.RUNS / f"rest_{tutor}_{seed}.pkl", "rb")); me = r["meta"]
        ix = pd.Series(np.arange(len(m)), pd.MultiIndex.from_frame(m[["user", "sk"]])).loc[pd.MultiIndex.from_frame(me[["user", "sk"]])].to_numpy()
        J = I[ix]; assert (np.where(M[ix], d.correct.to_numpy()[J], 0) == r["X"]).all()
        T = c.apply(c.lines(r["X"], r["P"], r["M"], d.row.to_numpy()[J], info), mod)
        T = T.assign(rating=me.rating.to_numpy()[T.i])[(me.n_rated >= 3).to_numpy()[T.i]]
        o = {"raw": T.raw}
        for n, q in (("old", ["z", "early"]), ("old_rating", ["z", "early", "rating"]), ("context", c.SETS["context"]), ("context_rating", c.SETS["context"] + ["rating"])):
            o[n] = LogisticRegression(C=100, max_iter=500).fit(A[q], A.y, sample_weight=A.w).predict_proba(T[q])[:, 1]
        Q.append(pd.DataFrame({n: ((T.y - p) ** 2 * T.w).groupby(T.i).sum() for n, p in o.items()}))
    Q = sum(Q) / len(Q); u = me.cls.to_numpy()[Q.index]
    S, n = Q.groupby(u).sum(), Q.groupby(u).size().to_numpy()
    ix = np.random.default_rng(11).integers(0, len(n), (1000, len(n))); b = S.to_numpy()[ix].sum(1); col = list(S)
    pc = lambda t, x, y: 100 * (t[..., col.index(x)] - t[..., col.index(y)]) / t[..., col.index("raw")]
    out = dict(n=len(Q), classes=len(n), **{k: [round(float(pc(S.sum().to_numpy(), x, y)), 3)] + np.percentile(pc(b, x, y), [2.5, 97.5]).round(3).tolist()
               for k, x, y in (("rating_beyond_old", "old_rating", "old"), ("rating_beyond_context", "context_rating", "context"), ("context_vs_tutor", "context", "raw"))})
    json.dump(out, open(s.RUNS / f"rating_context_{tutor}.json", "w")); print(tutor, out, flush=True)


if len(sys.argv) > 1: main(sys.argv[1])
else: json.dump({t: json.load(open(s.RUNS / f"rating_context_{t}.json")) for t in ("bkt", "pfa", "dkt")}, open(ROOT / "results/rating_context.json", "w"), indent=1)
