"""Follow-up checks on Study 1 (exploratory, run after seeing its results).

noise       Are 'unreliable' learners misread by the tutor, or just hard to predict?
            Learners simulated from the fitted BKT are read correctly by
            construction, so whatever a score achieves on them is response noise.
correction  Can the first K answers improve the tutor's later predictions?
            Compares the prior refit ('re-read') with a small logistic correction
            learned on familiar learners and applied to the held-out school.

Needs results/sequences_full.pkl (written by run_experiment.py).
"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent))
import bkt

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
K, SIMS, B = 5, 5, 1000
SCORES = ["evidence", "confidence", "accuracy"]


def features(X, P, M):
    p = np.clip(P, 1e-6, 1 - 1e-6)
    F = M.copy(); F[:, :K] = False
    x5, p5, res, var = X[:, :K], p[:, :K], X - P, (P * (1 - P) * F).sum(1)
    return dict(evidence=(x5 * np.log(p5) + (1 - x5) * np.log(1 - p5)).mean(1),
                confidence=2 * np.abs(P[:, K] - 0.5), accuracy=x5.mean(1),
                early=(x5 - p5).sum(1) / np.sqrt((p5 * (1 - p5)).sum(1)),
                future=(res * F).sum(1) / np.sqrt(var),
                brier=(res ** 2 * F).sum(1) / F.sum(1))


def new_school(D):
    """Add the two targets and keep the held-out-school rows."""
    D = D.reset_index(drop=True)
    q75 = D[D.split == "in_dist"].groupby("fold").brier.quantile(0.75)
    D["unreliable"] = D.brier > D.fold.map(q75)
    D["misfit"] = D.future.abs() > 1.645
    return D[D.split == "new_school"].reset_index(drop=True)


def ci(v):
    return [round(float(q), 5) for q in np.percentile(v, [2.5, 97.5])]


R = pd.read_pickle(ROOT / "results/sequences_full.pkl")
params = json.load(open(ROOT / "results/bkt_params.json"))
rng = np.random.default_rng(7)
real, sims, steps = [], [[] for _ in range(SIMS)], []
for (sch, sk), g in R.groupby(["heldout", "skill"]):
    l0, t, gu, s = pr = params[f"{sch}|{sk}"]
    X, M = bkt.pad(g._x.tolist())
    P, _ = bkt.forward(pr, X, M)
    base = g[["user", "skill", "school", "fold", "split", "brier_adapt"]].reset_index(drop=True)
    f = base.assign(**features(X, P, M))
    real.append(f)
    i, j = np.nonzero(M[:, K:])
    steps.append(f.iloc[i].reset_index(drop=True).assign(y=X[i, j + K], p=P[i, j + K]))
    for r in range(SIMS):
        L, Y = rng.random(len(X)) < l0, np.zeros_like(X)
        for c in range(X.shape[1]):
            Y[:, c] = rng.random(len(X)) < np.where(L, 1 - s, gu)
            L = L | (rng.random(len(X)) < t)
        Y *= M
        sims[r].append(base.assign(**features(Y, bkt.forward(pr, Y, M)[0], M)))
N = new_school(pd.concat(real))
S = [new_school(pd.concat(x)) for x in sims]


def auc(D, y, c):
    return roc_auc_score(D[y], -D[c])


out = dict(n=len(N), noise={}, misfit_rate=dict(real=float(N.misfit.mean()), simulated=float(np.mean([q.misfit.mean() for q in S]))))
ix, users = N.groupby("user").indices, N.user.unique()
boot = np.random.default_rng(1)
samples = [N.iloc[np.concatenate([ix[u] for u in boot.choice(users, len(users))])] for _ in range(300)]
for y in ["unreliable", "misfit"]:
    out["noise"][y] = {c: dict(real=auc(N, y, c), simulated=float(np.mean([auc(q, y, c) for q in S]))) for c in SCORES}
    out["noise"][y]["evidence_minus_accuracy_ci"] = ci([auc(q, y, "evidence") - auc(q, y, "accuracy") for q in samples])
corr = lambda D: float(np.corrcoef(D.early, D.future)[0, 1])
out["early_future_r"] = dict(real=corr(N), simulated=float(np.mean([corr(q) for q in S])),
                             per_school={str(k): corr(g) for k, g in N.groupby("school")})

T = pd.concat(steps, ignore_index=True)
T["logit"] = np.log(T.p / (1 - T.p))
for name, cols in {"recalibrate": ["logit"], "recalibrate_early": ["logit", "early"]}.items():
    for _, g in T.groupby("fold"):
        a, b = g[g.split == "in_dist"], g[g.split == "new_school"]
        w = 1 / a.groupby(["user", "skill"]).y.transform("size")
        m = LogisticRegression(C=100).fit(a[cols], a.y, sample_weight=w)
        T.loc[b.index, name] = (m.predict_proba(b[cols])[:, 1] - b.y) ** 2
T = T[T.split == "new_school"]
Q = T.groupby(["user", "skill", "school"]).agg(brier=("brier", "first"), reread=("brier_adapt", "first"),
        recalibrate=("recalibrate", "mean"), recalibrate_early=("recalibrate_early", "mean")).reset_index()


def gains(q):
    """Brier change x 1000 (negative = better), learner bootstrap."""
    acts = ["reread", "recalibrate", "recalibrate_early"]
    d = q[acts].sub(q.brier, axis=0).mul(1000).assign(user=q.user, n=1).groupby("user").sum().to_numpy()
    b = d[np.random.default_rng(2).integers(0, len(d), (B, len(d)))].sum(1)
    return dict(n=len(q), **{a: dict(change=float(d[:, i].sum() / len(q)), ci=ci(b[:, i] / b[:, -1])) for i, a in enumerate(acts)})


out["correction"] = dict(all=gains(Q), without_largest_school=gains(Q[Q.school != 2770]),
                         per_school={str(k): gains(g) for k, g in Q.groupby("school")})
json.dump(out, open(ROOT / "results/noise_check.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "correction"}, indent=1))
for k in ["all", "without_largest_school"]:
    print(k, out["correction"][k])
for k, v in out["correction"]["per_school"].items():
    print(k, v["recalibrate_early"])
