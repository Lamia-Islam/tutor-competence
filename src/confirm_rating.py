"""Part 3 of PROTOCOL.md: learner confidence ratings on untouched Eedi classes.

python src/confirm_rating.py <bkt|pfa|dkt> <seed>   fit on the Part 2 classes, predict the new ones
python src/confirm_rating.py                        score all, writes results/rating.json and .md
"""
import json, pickle, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT, K, load
from replicate import auc, features, logit
import tutors

warnings.filterwarnings("ignore", category=FutureWarning)
RUNS, B = ROOT / "data/runs", 1000


def add_ratings(meta, d, I, M):
    """Ratings on the first K answers, and the learner's mean rating on everything answered earlier (other skills)."""
    r = np.where(M, d.rating.to_numpy()[I], np.nan)[:, :K]
    ok, first = np.isfinite(r).sum(1), I[:, 0]
    n = (d.rating.notna().groupby(d.user).cumsum() - d.rating.notna()).to_numpy()[first]
    s = (d.rating.fillna(0).groupby(d.user).cumsum() - d.rating.fillna(0)).to_numpy()[first]
    t = d.minute.to_numpy()[I]
    return meta.assign(n_rated=ok, rating=np.nansum(r, 1) / np.maximum(ok, 1) / 100, n_other=n, other=s / np.maximum(n, 1) / 100,
                       ordered=t[:, K] > t[:, K - 1], cls=meta.user.map(d.groupby("user").cls.first()))


def predict(tutor, seed):
    old, skills, _ = load("eedi")
    new = pd.read_csv(ROOT / "data/raw/eedi_rest.csv")
    new = new[new.skill.isin(skills)]
    assert not set(new.user) & set(old.user) and not set(new.cls) & set(old.cls)
    new["sk"] = new.skill.map({s: i for i, s in enumerate(skills)})
    five = new.groupby(["user", "sk"]).head(K).groupby(["user", "sk"]).rating.count()
    size = new.groupby(["user", "sk"]).size()
    users = set(five[(five >= 3) & (size >= K + 3)].reset_index().user)
    d = pd.concat([old, new[new.user.isin(users)]], ignore_index=True)
    d["item"] = np.arange(len(d))
    tr, ev = d.iloc[:len(old)], d.iloc[len(old):]
    meta, I, M = tutors.table(d, users)
    X = np.where(M, d.correct.to_numpy()[I], 0).astype(float)
    if tutor == "dkt": P = tutors.run_dkt(d, tr, ev, I, M, seed, simulate=False)[0]
    else: P = dict(bkt=tutors.run_bkt, pfa=tutors.run_pfa)[tutor](d, tr, meta, X, M, np.random.default_rng(0), 0)[0]
    pickle.dump(dict(meta=add_ratings(meta, d, I, M), X=X, P=P, M=M), open(RUNS / f"rest_{tutor}_{seed}.pkl", "wb"))


def steps(meta, X, P, M):
    f = meta.reset_index(drop=True).assign(**features(X, P, M))
    keep = np.flatnonzero(f.n_rated >= 3)
    f, X, P, M = f.iloc[keep].reset_index(drop=True), X[keep], P[keep], M[keep]
    i, j = np.nonzero(M[:, K:]); j = j + K
    T = f.iloc[i][["early", "rating", "other", "n_other"]].reset_index(drop=True).assign(i=i, y=X[i, j], z=logit(P[i, j]), w=1 / np.bincount(i)[i])
    f["z0"], f["over"] = logit(P[np.arange(len(P)), K]), f.future < -1.645
    return f, T


def score(tutor, seed, d_old):
    tabs = []
    for fold in range(5):
        r = pickle.load(open(RUNS / f"eedi_{tutor}_{fold}_{seed}.pkl", "rb"))
        k = (r["meta"].split == "new_school").to_numpy()
        m, I, M = tutors.table(d_old, set(r["meta"].user[k]))
        m = add_ratings(m, d_old, I, M).set_index(["user", "sk"])
        key = pd.MultiIndex.from_frame(r["meta"].loc[k, ["user", "sk"]])
        tabs.append(steps(m.loc[key].reset_index(), r["X"][k], r["P"][k], r["M"][k]))
    r = pickle.load(open(RUNS / f"rest_{tutor}_{seed}.pkl", "rb"))
    f, T = steps(r["meta"], r["X"], r["P"], r["M"])
    A, F0 = pd.concat([t for _, t in tabs]), pd.concat([t for t, _ in tabs])
    coef = {}
    for name, c, sub in (("base", ["z", "early"], 0), ("rated", ["z", "early", "rating"], 0),
                         ("trait", ["z", "early", "other"], 3), ("both", ["z", "early", "other", "rating"], 3)):
        a, b = A[A.n_other >= sub], T[T.n_other >= sub]
        m = LogisticRegression(C=100).fit(a[c], a.y, sample_weight=a.w); coef[name] = dict(zip(c, m.coef_[0].round(3).tolist()))
        f[name] = ((b.y - m.predict_proba(b[c])[:, 1]) ** 2 * b.w).groupby(b.i).sum()
    for name, c in (("s_base", ["z0", "early"]), ("s_rated", ["z0", "early", "rating"])):
        f[name] = LogisticRegression(C=100).fit(F0[c], F0.over).decision_function(f[c])
    return f.sort_values(["user", "sk"]).reset_index(drop=True), coef


def stats(f):
    o, t = f[f.ordered], f[f.trait.notna()]
    y = f.over.to_numpy()
    return dict(F1=1000 * (f.rated - f.base).mean(), F2=1000 * (o.rated - o.base).mean(), F3=1000 * (t.both - t.trait).mean(),
                F4=auc(y, f.s_rated.to_numpy()) - auc(y, f.s_base.to_numpy()), auc_base=auc(y, f.s_base.to_numpy()), auc_rated=auc(y, f.s_rated.to_numpy()),
                brier=f.brier.mean(), base=1000 * (f.base - f.brier).mean(), total=1000 * (f.rated - f.brier).mean(), over=y.mean())


if __name__ == "__main__":
    if len(sys.argv) > 1: predict(sys.argv[1], int(sys.argv[2])); sys.exit()
    d_old, out = load("eedi")[0], {}
    for tutor in ("bkt", "pfa", "dkt"):
        S = [score(tutor, s, d_old) for s in (range(5) if tutor == "dkt" else [0])]
        fs = [f for f, _ in S]; avg = lambda L: {k: float(np.mean([x[k] for x in L])) for k in L[0]}
        pt = avg([stats(f) for f in fs]); ix = fs[0].groupby("cls").indices; cl = np.array(list(ix)); rng = np.random.default_rng(3)
        bs = [avg([stats(f.iloc[t]) for f in fs]) for t in (np.concatenate([ix[c] for c in rng.choice(cl, len(cl))]) for _ in range(B))]
        ci = {k: [float(q) for q in np.percentile([b[k] for b in bs], [2.5, 97.5])] for k in pt}
        f = fs[0]; g = f.groupby([pd.cut(f.accuracy, [-.1, .3, .7, 1], labels=["0-1 right", "2-3 right", "4-5 right"]), pd.cut(f.rating, [-.1, .5, .8, 1], labels=["low", "mid", "high"])], observed=True)
        out[tutor] = dict(n=len(f), learners=int(f.user.nunique()), classes=len(cl), n_ordered=int(f.ordered.sum()), n_trait=int(f.trait.notna().sum()), value=pt, ci=ci,
                          supported=dict(F1=ci["F1"][1] < 0, F2=ci["F2"][1] < 0, F3=ci["F3"][1] < 0, F4=ci["F4"][0] > 0), weights=S[0][1],
                          future_z={f"{a} / {b}": [int(len(x)), round(float(x.future.mean()), 3)] for (a, b), x in g})
    json.dump(out, open(ROOT / "results/rating.json", "w"), indent=1)
    c = lambda r, k, f="{:+.2f}": f"{f.format(r['value'][k])} [{f.format(r['ci'][k][0])}, {f.format(r['ci'][k][1])}]"
    L = ["| | BKT | PFA | DKT |", "|---|---|---|---|"]
    row = lambda n, f: L.append(f"| {n} | " + " | ".join(f(r) for r in out.values()) + " |")
    row("Sequences / learners / classes", lambda r: f"{r['n']} / {r['learners']} / {r['classes']}")
    row("Brier of the tutor", lambda r: f"{r['value']['brier']:.3f}")
    row("Correction without rating, ×10⁻³", lambda r: c(r, "base")); row("Correction with rating, ×10⁻³", lambda r: c(r, "total"))
    row("F1 rating adds, ×10⁻³", lambda r: c(r, "F1")); row("F2 same, clear time order", lambda r: c(r, "F2")); row("F3 beyond rating on other skills", lambda r: c(r, "F3"))
    row("AUROC too optimistic, without / with rating", lambda r: f"{r['value']['auc_base']:.3f} / {r['value']['auc_rated']:.3f}"); row("F4 AUROC gain", lambda r: c(r, "F4", "{:+.3f}"))
    for k in ("F1", "F2", "F3", "F4"): row(k, lambda r: "yes" if r["supported"][k] else "no")
    (ROOT / "results/rating.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
    for t, r in out.items(): print(t, r["weights"], r["future_z"], r["n_ordered"], r["n_trait"])
