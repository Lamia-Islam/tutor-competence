"""Score the predictions in PROTOCOL.md from data/runs (written by tutors.py). Writes results/replication.json and .md."""
import json, pickle, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT, K, N_SCHOOLS

warnings.filterwarnings("ignore", category=FutureWarning)
B = 1000
clip = lambda p: np.clip(p, 1e-6, 1 - 1e-6)
logit = lambda p: np.log(clip(p) / (1 - clip(p)))


def auc(y, s):
    r, n = rankdata(s), y.sum()
    return (r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def features(X, P, M):
    p, F = clip(P), M.copy(); F[:, :K] = False
    x5, p5 = X[:, :K], p[:, :K]
    return dict(evidence=(x5 * np.log(p5) + (1 - x5) * np.log(1 - p5)).mean(1), confidence=2 * abs(P[:, K] - .5),
                accuracy=x5.mean(1), early=(x5 - p5).sum(1) / np.sqrt((p5 * (1 - p5)).sum(1)),
                future=((X - P) * F).sum(1) / np.sqrt((P * (1 - P) * F).sum(1)), brier=((X - P) ** 2 * F).sum(1) / F.sum(1))


def full_shift(X, P):
    """Maximum-likelihood logit shift per learner from the first K answers, limited to +-3."""
    grid, z = np.linspace(-3, 3, 121), logit(P)
    q = clip(1 / (1 + np.exp(-(z[:, :K, None] + grid))))
    ll = (X[:, :K, None] * np.log(q) + (1 - X[:, :K, None]) * np.log(1 - q)).sum(1)
    return 1 / (1 + np.exp(-(z + grid[ll.argmax(1)][:, None])))


def setting(ds, tutor, seed):
    real, sims, steps = [], None, []
    for fold in range(N_SCHOOLS[ds]):
        r = pickle.load(open(ROOT / f"data/runs/{ds}_{tutor}_{fold}_{seed}.pkl", "rb"))
        X, P, M, meta = r["X"], r["P"], r["M"], r["meta"]
        f = meta.assign(**features(X, P, M))
        i, j = np.nonzero(M[:, K:]); j = j + K
        y, z, e, a = X[i, j], logit(P[i, j]), f.early.to_numpy()[i], (meta.split == "in_dist").to_numpy()[i]
        w = 1 / np.bincount(i)[i]
        A = r["adapt"] if r["adapt"] is not None else full_shift(X, P)
        se = lambda p: np.bincount(i, (y - p) ** 2 * w, len(X))
        f["full_fit"] = se(A[i, j])
        for name, c in dict(recal=[z], recal_early=[z, e]).items():
            c = np.column_stack(c)
            m = LogisticRegression(C=100).fit(c[a], y[a], sample_weight=w[a])
            f[name] = se(m.predict_proba(c)[:, 1])
        if ds == "eedi":
            f["row"] = [f"{fold}-{k}" for k in range(len(f))]
            steps.append(pd.DataFrame(dict(row=f.row.to_numpy()[i], fold=fold, y=y, z=z, e=e, w=w))[(f.split == "new_school").to_numpy()[i] & (f.n_rated >= 3).to_numpy()[i]])
        real.append(f)
        g = [meta.assign(**features(Y, Q, M)) for Y, Q in r["sims"]]
        sims = [g] if sims is None else sims + [g]

    if steps:                                                         # S1: add the learner's own confidence rating
        T, F = pd.concat(steps), pd.concat(real).set_index("row")
        T["rating"] = F.rating.reindex(T.row).to_numpy()
        for name, c in dict(no_rating=["z", "e"], with_rating=["z", "e", "rating"]).items():
            for fold in T.fold.unique():
                a, b = T[T.fold != fold], T[T.fold == fold]
                q = LogisticRegression(C=100).fit(a[c], a.y, sample_weight=a.w).predict_proba(b[c])[:, 1]
                F.loc[b.row.unique(), name] = ((b.y - q) ** 2 * b.w).groupby(b.row, sort=False).sum()
        real = [F.reset_index(drop=True)]

    def label(D):
        D = D.reset_index(drop=True)
        q = D[D.split == "in_dist"].groupby("fold").brier.quantile(.75)
        D["unreliable"], D["misfit"] = D.brier > D.fold.map(q), D.future.abs() > 1.645
        return D[D.split == "new_school"].sort_values(["fold", "user", "sk"]).reset_index(drop=True)
    return label(pd.concat(real)), [label(pd.concat([g[k] for g in sims])) for k in range(len(sims[0]))]


ACTS, SC = ["full_fit", "recal", "recal_early"], ["evidence", "confidence", "accuracy"]


def stats(N):
    o = {f"{y}|{c}": auc(N[y].to_numpy(), -N[c].to_numpy()) for y in ("unreliable", "misfit") for c in SC}
    o["ev-acc"], o["misfit-ev-acc"] = o["unreliable|evidence"] - o["unreliable|accuracy"], o["misfit|evidence"] - o["misfit|accuracy"]
    o["misfit_rate"], o["brier"] = N.misfit.mean(), N.brier.mean()
    o["early_r"] = np.corrcoef(N.early, N.future)[0, 1]
    for a in ACTS: o[a] = 1000 * (N[a] - N.brier).mean()
    o["early_adds"] = o["recal_early"] - o["recal"]
    if "with_rating" in N:
        q = N[N.with_rating.notna()]
        o["rating_adds"] = 1000 * (q.with_rating - q.no_rating).mean()
    return o


def run(ds, tutor, strict=False):
    data = [setting(ds, tutor, s) for s in (range(5) if tutor == "dkt" else [0])]
    reals = [r for r, _ in data]
    mean = lambda L: {k: float(np.mean([x[k] for x in L])) for k in L[0]}
    sim = mean([stats((q[q.ordered] if strict else q).assign(full_fit=0., recal=0., recal_early=0.)) for _, S in data for q in S])
    unit = "cls" if ds == "eedi" else "user"
    if strict: reals = [r[r.ordered].reset_index(drop=True) for r in reals]
    per_seed = [stats(r) for r in reals]; pt = mean(per_seed)
    ix = reals[0].groupby(unit).indices; users = np.array(list(ix)); rng = np.random.default_rng(1)
    boots = []
    for _ in range(B):
        take = np.concatenate([ix[u] for u in rng.choice(users, len(users))])
        boots.append(mean([stats(r.iloc[take]) for r in reals]))
    ci = {k: [float(np.percentile([b[k] for b in boots], q)) for q in (2.5, 97.5)] for k in pt}
    share = (sim["unreliable|evidence"] - .5) / (pt["unreliable|evidence"] - .5)
    v = dict(N1=ci["ev-acc"][1] < .02, N2=share >= .5, N3=ci["misfit_rate"][0] > sim["misfit_rate"],
             C1=ci["recal_early"][1] < 0, C2=ci["early_adds"][1] < 0, C3=ci["full_fit"][0] > 0)
    if "rating_adds" in pt: v["S1"] = ci["rating_adds"][1] < 0
    rated = reals[0][reals[0].with_rating.notna()] if "with_rating" in reals[0] else None
    sch = {str(s): dict(n=int((reals[0].school == s).sum()), **{a: float(np.mean([1000 * (r[a] - r.brier)[r.school == s].mean() for r in reals])) for a in ACTS})
           for s in reals[0].school.unique()}
    return dict(dataset=ds, tutor=tutor, n=len(reals[0]), learners=int(reals[0].user.nunique()), real=pt, ci=ci, simulated={k: x for k, x in sim.items() if k not in ACTS + ["early_adds", "rating_adds"]},
                units=len(users), rated=None if rated is None else dict(n=len(rated), learners=int(rated.user.nunique()), classes=int(rated.cls.nunique())),
                noise_share=float(share), supported={k: bool(x) for k, x in v.items()}, per_school=sch,
                seed_range={k: [float(min(s[k] for s in per_seed)), float(max(s[k] for s in per_seed))] for k in pt} if tutor == "dkt" else None)


def report(R, path, title, test):
    keys = [k for k in ("N1", "N2", "N3", "C1", "C2", "C3", "S1") if k in R[0]["supported"]]
    votes = {k: sum(r["supported"][k] for r in test) for k in keys}
    json.dump({"settings": R, f"supported_of_{len(test)}": votes}, open(ROOT / f"results/{path}.json", "w"), indent=1)
    c = lambda r, k, f="{:+.2f}": f"{f.format(r['real'][k])} [{f.format(r['ci'][k][0])}, {f.format(r['ci'][k][1])}]"
    L = ["| | " + " | ".join(title(r) for r in R) + " |", "|---" * (len(R) + 1) + "|"]
    row = lambda n, f: L.append(f"| {n} | " + " | ".join(f(r) for r in R) + " |")
    row("Sequences / learners", lambda r: f"{r['n']} / {r['learners']}")
    row("Brier", lambda r: f"{r['real']['brier']:.3f}")
    for s in SC: row(f"AUROC unreliable, {s} (simulated)", lambda r: f"{r['real']['unreliable|' + s]:.3f} ({r['simulated']['unreliable|' + s]:.3f})")
    row("Evidence − accuracy", lambda r: c(r, "ev-acc", "{:+.3f}"))
    row("Noise share of evidence", lambda r: f"{r['noise_share']:.2f}")
    row("Misfit rate % (simulated)", lambda r: f"{100 * r['real']['misfit_rate']:.1f} ({100 * r['simulated']['misfit_rate']:.1f})")
    for s in SC: row(f"AUROC misfit, {s}", lambda r: f"{r['real']['misfit|' + s]:.3f}")
    row("Early vs future residual r (simulated)", lambda r: f"{r['real']['early_r']:.2f} ({r['simulated']['early_r']:.2f})")
    for k, n in dict(full_fit="Full fit", recal="Recalibrate", recal_early="Recalibrate + early error", early_adds="Early error beyond recalibration", rating_adds="Learner's rating beyond early error").items():
        if k in R[0]["real"]: row(f"{n}, Brier change ×10⁻³", lambda r: c(r, k))
    for k in keys: row(k, lambda r: "yes" if r["supported"][k] else "no")
    L += ["", f"Supported in the {len(test)} test settings: " + ", ".join(f"{k} {v}/{len(test)}" for k, v in votes.items())]
    (ROOT / f"results/{path}.md").write_text("\n".join(L) + "\n"); print("\n".join(L), "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a:
        strict = len(a) > 2 and a[2] == "ordered"
        json.dump(run(a[0], a[1], strict), open(ROOT / f"data/runs/{a[0]}_{a[1]}{'_ordered' if strict else ''}.json", "w")); sys.exit()
    get = lambda n: json.load(open(ROOT / f"data/runs/{n}.json"))
    name = lambda r: f"{r['dataset'].replace('as', '')} {r['tutor'].upper()}"
    R = [get(f"{d}_{t}") for d in ("as2009", "as2017") for t in ("bkt", "pfa", "dkt")]
    report(R, "replication", name, [r for r in R if (r["dataset"], r["tutor"]) != ("as2009", "bkt")])
    for s, p in (("", "eedi"), ("_ordered", "eedi_ordered")):
        R = [get(f"eedi_{t}{s}") for t in ("bkt", "pfa", "dkt")]
        report(R, p, name, R)
