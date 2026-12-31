"""Part 4 of PROTOCOL.md: what one confidence rating adds after one answer, by how much history the learner has.

python src/cold_start.py <bkt|pfa|dkt> <seed>   fit on the Part 2 classes, predict the second answer elsewhere
python src/cold_start.py                        score all, writes results/cold_start.json and .md
"""
import json, sys, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import tutors
from data import ROOT, load
from replicate import logit

warnings.filterwarnings("ignore", category=FutureWarning)
RUNS, B = ROOT / "data/runs", 2000
BINS, NAMES = [-1, 0, 9, 49, 10 ** 9], ["0", "1-9", "10-49", "50+"]


def pool(name, skills, only_raters):
    d = pd.read_csv(ROOT / f"data/raw/eedi_{name}.csv")
    g = d.groupby("user").correct
    d["past"], d["seen"] = g.cumcount(), g.cumsum() - d.correct
    d["acc"] = np.log((d.seen + 1) / (d.past - d.seen + 1))
    d["rate_share"] = d.rating.notna().groupby(d.user).transform("mean")
    d["n_group"] = d.groupby("cls").user.transform("nunique")
    d = d[d.skill.isin(skills)]
    first = d[~d.duplicated(["user", "skill"])]
    if only_raters: d = d[d.user.isin(first[first.rating.notna()].user)]
    return d.assign(sk=d.skill.map({s: i for i, s in enumerate(skills)}))


def predict(tutor, seed):
    old, skills, _ = load("eedi")
    parts = [pool("rest", skills, True).assign(part="fit"), pool("outside", skills, False).assign(part="test")]
    d = pd.concat([old] + parts, ignore_index=True)
    d["item"] = np.arange(len(d))
    tr, ev = d.iloc[:len(old)], d.iloc[len(old):]
    assert not set(tr.user) & set(ev.user) and not set(parts[0].user) & set(parts[1].user)
    meta, I, M = tutors.table(ev, set(ev.user), 2)
    X = np.where(M, d.correct.to_numpy()[I], 0).astype(float)
    if tutor == "dkt": P = tutors.run_dkt(d, tr, ev, I, M, seed, simulate=False)[0]
    else: P = dict(bkt=tutors.run_bkt, pfa=tutors.run_pfa)[tutor](d, tr, meta, X, M, np.random.default_rng(0), 0)[0]
    a = d.loc[I[:, 0], ["part", "cls", "past", "acc", "rating", "rate_share", "n_group", "minute"]].reset_index(drop=True)
    f = pd.concat([meta, a], axis=1).assign(x1=X[:, 0], err=X[:, 0] - P[:, 0], z=logit(P[:, 1]), y=X[:, 1], hist=lambda t: pd.cut(t.past, BINS, labels=NAMES).astype(str))
    f.to_pickle(RUNS / f"cold_{tutor}_{seed}.pkl")


def score(f):
    A, T = f[(f.part == "fit") & f.rating.notna()], f[f.part == "test"].copy()
    A, T = (x.assign(rating=x.rating / 100) for x in (A, T))
    # who rates: cross-fitted by learner, without using the second answer
    month = pd.to_datetime(T.minute).dt.year * 12 + pd.to_datetime(T.minute).dt.month
    Z = np.column_stack([T.x1, T.z, np.log1p(T.past), T.acc, T.sk, month]); r = T.rating.notna().to_numpy(); part = T.user.to_numpy() % 5
    e = np.zeros(len(T))
    for k in range(5):
        e[part == k] = HistGradientBoostingClassifier(max_depth=4, max_iter=150, random_state=0).fit(Z[part != k], r[part != k]).predict_proba(Z[part == k])[:, 1]
    T["w"] = 1 / np.clip(e, 1e-4, 1); T = T[r]; T["w"] = T.w.clip(upper=T.w.quantile(.99))
    coef = {}
    for h in NAMES:
        a, b = A[A["hist"] == h], T[T["hist"] == h]
        for name, c in (("without", ["z", "err", "acc"]), ("with", ["z", "err", "acc", "rating"])):
            m = LogisticRegression(C=100, max_iter=500).fit(a[c], a.y); coef[f"{h}|{name}"] = dict(zip(c, m.coef_[0].round(3).tolist()))
            T.loc[b.index, name] = (b.y - m.predict_proba(b[c])[:, 1]) ** 2
    return T.assign(unit=np.where(T.n_group > 60, "u" + T.user.astype(str), "g" + T.cls.astype(str)), gain=1000 * (T["with"] - T.without), raw=1000 * (T.y - 1 / (1 + np.exp(-T.z))) ** 2), coef


def main():
    out = {}
    for tutor in ("bkt", "pfa", "dkt"):
        S = [score(pd.read_pickle(RUNS / f"cold_{tutor}_{s}.pkl")) for s in (range(5) if tutor == "dkt" else [0])]
        T = S[0][0].copy()
        for c in ("gain", "without", "raw"): T[c] = np.mean([s[c].to_numpy() for s, _ in S], 0)
        T["w"] = np.mean([s.w.to_numpy() for s, _ in S], 0)
        w = {h: (T["hist"] == h).to_numpy().astype(float) for h in NAMES}
        w |= {"0-9": w["0"] + w["1-9"], "all": np.ones(len(T)), "ipw": T.w.to_numpy(), "habitual": (T.rate_share >= .8).to_numpy().astype(float)}
        W, u = pd.DataFrame(w, index=T.index), T.unit
        num, den = (W.mul(T.gain, axis=0)).groupby(u).sum().to_numpy(), W.groupby(u).sum().to_numpy()
        ix = np.random.default_rng(5).integers(0, len(num), (B, len(num)))
        b = num[ix].sum(1) / den[ix].sum(1); pt = num.sum(0) / den.sum(0); K = list(W)
        ci = {k: np.percentile(b[:, i], [2.5, 97.5]).tolist() for i, k in enumerate(K)}
        dif, lo = pt[K.index("0-9")] - pt[K.index("50+")], b[:, K.index("0-9")] - b[:, K.index("50+")]
        out[tutor] = dict(n={k: int((W[k] > 0).sum()) for k in K}, learners=int(T.user.nunique()), learners_new=int(T[T["hist"] == "0"].user.nunique()), units=len(num), gain={k: float(p) for k, p in zip(K, pt)}, ci=ci,
                          G2=[float(dif)] + np.percentile(lo, [2.5, 97.5]).tolist(), brier_without={h: float(T.without[T["hist"] == h].mean()) for h in NAMES},
                          supported=dict(G1=ci["0"][1] < 0, G2=bool(np.percentile(lo, 97.5) < 0), G3=ci["ipw"][1] < 0, G4=ci["habitual"][1] < 0), weights=S[0][1])
    json.dump(out, open(ROOT / "results/cold_start.json", "w"), indent=1)
    L = ["| Brier change from one rating, ×10⁻³ | Sequences | BKT | PFA | DKT |", "|---|---|---|---|---|"]
    c = lambda p, q: f"{p:+.2f} [{q[0]:+.2f}, {q[1]:+.2f}]"
    label = {**{h: f"History {h}" for h in NAMES}, "0-9": "History 0-9", "all": "All", "ipw": "All, weighted for who rates (G3)", "habitual": "Learners who rate at least 80% (G4)"}
    for k in label: L.append(f"| {label[k]} | {out['bkt']['n'][k]} | " + " | ".join(c(r["gain"][k], r["ci"][k]) for r in out.values()) + " |")
    L.append("| History 0-9 minus 50+ (G2) | | " + " | ".join(c(r["G2"][0], r["G2"][1:]) for r in out.values()) + " |")
    for g in ("G1", "G2", "G3", "G4"): L.append(f"| {g} | | " + " | ".join("yes" if r["supported"][g] else "no" for r in out.values()) + " |")
    (ROOT / "results/cold_start.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
    r = out["bkt"]; print(r["learners"], r["learners_new"], r["units"], {t: x["brier_without"] for t, x in out.items()}); print({t: {h: x["weights"][h + "|with"] for h in NAMES} for t, x in out.items()})


if __name__ == "__main__":
    predict(sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 1 else main()
