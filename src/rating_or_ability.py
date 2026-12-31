"""Exploratory follow-up to Part 3 (added after seeing it): is the rating more than a stand-in for general ability?

Adds the learner's accuracy on earlier answers in other skills to the correction, then the ratings on top.
Weights come from the Part 2 classes, the test is on the new classes. Writes results/rating_ability.json.
"""
import json, pickle
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import confirm_rating as cr
import tutors
from data import ROOT, load

MIN = 10          # earlier answers in other skills needed
SETS = dict(base=["z", "early"], rated=["z", "early", "rating"], able=["z", "early", "acc_other"],
            able_rated=["z", "early", "acc_other", "rating"], able_other=["z", "early", "acc_other", "other"],
            able_both=["z", "early", "acc_other", "other", "rating"])


def past(d):
    """Logit of smoothed accuracy on all earlier answers, per row position."""
    g = d.groupby("user").correct
    n, s = g.cumcount(), g.cumsum() - d.correct
    p = (s + 1) / (n + 2)
    return n.to_numpy(), np.log(p / (1 - p)).to_numpy()


old, skills, _ = load("eedi")
new = pd.read_csv(ROOT / "data/raw/eedi_rest.csv"); new = new[new.skill.isin(skills)]
new["sk"] = new.skill.map({s: i for i, s in enumerate(skills)})


def attach(d, users):
    d = d[d.user.isin(users)].reset_index(drop=True)
    n, a = past(d)
    first = ~d.duplicated(["user", "sk"])
    return d.loc[first, ["user", "sk"]].assign(n_past=n[first], acc_other=a[first])


out = {}
for tutor in ("bkt", "pfa", "dkt"):
    res = []
    for seed in (range(5) if tutor == "dkt" else [0]):
        F, T = [], []
        for fold in range(5):
            r = pickle.load(open(cr.RUNS / f"eedi_{tutor}_{fold}_{seed}.pkl", "rb"))
            k = (r["meta"].split == "new_school").to_numpy()
            m, I, M = tutors.table(old, set(r["meta"].user[k]))
            m = cr.add_ratings(m, old, I, M).set_index(["user", "sk"])
            m = m.loc[pd.MultiIndex.from_frame(r["meta"].loc[k, ["user", "sk"]])].reset_index()
            f, t = cr.steps(m, r["X"][k], r["P"][k], r["M"][k])
            F.append(f); T.append(t.assign(user=f.user.to_numpy()[t.i], sk=f.sk.to_numpy()[t.i]))
        r = pickle.load(open(cr.RUNS / f"rest_{tutor}_{seed}.pkl", "rb"))
        f, t = cr.steps(r["meta"], r["X"], r["P"], r["M"]); t = t.assign(user=f.user.to_numpy()[t.i], sk=f.sk.to_numpy()[t.i])
        A = pd.concat(T).merge(attach(old, set(old.user)), on=["user", "sk"])
        Z = t.merge(attach(new, set(f.user)), on=["user", "sk"])
        ok = lambda x: x[(x.n_past >= MIN) & (x.n_other >= 3)]
        A, Z = ok(A), ok(Z)
        q = pd.DataFrame({n: ((Z.y - LogisticRegression(C=100).fit(A[c], A.y, sample_weight=A.w).predict_proba(Z[c])[:, 1]) ** 2 * Z.w).groupby(Z.i).sum() for n, c in SETS.items()})
        res.append(q.assign(cls=f.cls.reindex(q.index), user=f.user.reindex(q.index)))
    Q = sum(x[list(SETS)] for x in res) / len(res); c = res[0].cls
    D = 1000 * pd.DataFrame(dict(rating_alone=Q.rated - Q.base, ability_alone=Q.able - Q.base, rating_beyond_ability=Q.able_rated - Q.able,
                                 other_ratings_beyond_ability=Q.able_other - Q.able, rating_beyond_both=Q.able_both - Q.able_other))
    S, n = D.groupby(c).sum().to_numpy(), D.groupby(c).size().to_numpy()
    ix = np.random.default_rng(4).integers(0, len(n), (2000, len(n)))
    b = S[ix].sum(1) / n[ix].sum(1)[:, None]
    out[tutor] = dict(n=len(D), learners=int(res[0].user.nunique()), classes=len(n), **{k: [round(float(D[k].mean()), 3)] + np.percentile(b[:, i], [2.5, 97.5]).round(3).tolist() for i, k in enumerate(D)})
    print(tutor, out[tutor], flush=True)
json.dump(out, open(ROOT / "results/rating_ability.json", "w"), indent=1)
