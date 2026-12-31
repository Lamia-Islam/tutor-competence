"""Part 8 of PROTOCOL.md: what is a pupil's confidence rating made of, and how should it be read? (Eedi)

python src/confidence.py features <dev|test|outside>   first
python src/timescales.py <used|outside>                outside: everything fitted on the used classes, frozen; writes results/timescales.*

Ratings are first cleaned of the question (its difficulty, right or wrong, its usual rating) and of the learner's performance.
What is left is compared between pairs of ratings by the same learner in DIFFERENT topics, by the time between them:
covariance months apart = trait; extra covariance at shorter distances = slow drift, session state, short carry-over.
"""
import json, sys
import numba as nb, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from confidence import RUNS, boot, ols, summary, B
from data import ROOT

EDGE = np.array([0, 5, 60, 1440, 10080, 43200, 129600, 1e9])              # minutes: <5m, <1h, <1d, <1w, <30d, <90d, 90d+
NAME = ["<5 min", "5-60 min", "1-24 h", "1-7 days", "7-30 days", "30-90 days", "90+ days"]
Q, PERF, SHRINK, MINP = ["correct", "diff", "correct_diff"], ["local", "ability"], 10, 5


@nb.njit
def pairs(start, end, T, K, e, edge):
    """Per learner: sum of products and number of pairs, by same / other topic and time apart."""
    out = np.zeros((len(start), 2, len(edge) - 1, 2))
    for u in range(len(start)):
        for i in range(start[u], end[u]):
            for j in range(i + 1, end[u]):
                dt, q = T[j] - T[i], 0
                while dt >= edge[q + 1]: q += 1
                o = 0 if K[i] == K[j] else 1
                out[u, o, q, 0] += e[i] * e[j]; out[u, o, q, 1] += 1
    return out


def load(part):
    f = pd.concat([pd.read_pickle(RUNS / f"conf_{p}.pkl") for p in (("dev", "test") if part == "used" else ("outside",))], ignore_index=True)
    f["local"] = f.local.fillna(f["diff"]); size = f.groupby("cls").user.transform("nunique")
    f["unit"] = pd.factorize(np.where(size > 60, "u" + f.user.astype(str), "g" + f.cls.astype(str)))[0]
    return f.sort_values(["user", "minute"], kind="stable").reset_index(drop=True)


def clean(ref, f, same):
    """Ratings left over after the question and after performance. Question effects leave the learner's own ratings out."""
    X = lambda t, c: np.column_stack([np.ones(len(t)), t[c].to_numpy(float)]); w = np.ones(len(ref))
    b = ols(X(ref, Q), ref.rating.to_numpy(), w); r = ref.rating - X(ref, Q) @ b
    g = r.groupby(ref.question).agg(["sum", "count"]); s, n = (f.question.map(g[k]).fillna(0).to_numpy() for k in ("sum", "count")); e = f.rating.to_numpy() - X(f, Q) @ b
    if same:
        own = pd.Series(e).groupby([f.user, f.question]); s, n = s - own.transform("sum").to_numpy(), n - own.transform("size").to_numpy()
    qe = s / (n + SHRINK); e1 = e - qe
    return e1, X(f, Q) @ b + qe


def components(f, e, total):
    s = np.r_[0, np.flatnonzero(np.diff(f.user)) + 1]; t = np.r_[s[1:], len(f)]
    P = pairs(s, t, f.minute.to_numpy() / 6e7, pd.factorize(f.skill)[0], e, EDGE); unit = f.unit.to_numpy()[s]
    v = np.add.reduceat(e * e, s) / (t - s); rt = f.rating.to_numpy(); mu = rt.mean()
    use = (P[:, 1, :, 1] >= MINP)[:, [0, 1, 3, 6]].all(1)                     # the same learners at every distance
    def curve(o, keep):
        C = np.divide(P[:, o, :, 0], P[:, o, :, 1], out=np.zeros_like(P[:, o, :, 0]), where=P[:, o, :, 1] >= MINP); H = (P[:, o, :, 1] >= MINP) & keep[:, None]
        return C * H, H
    C, H = curve(1, use); S, HS = curve(0, use); raw = np.add.reduceat((rt - mu) ** 2, s) / (t - s)
    D = np.column_stack([C, H, S, HS, v * use, raw * use, use]).astype(float); k = len(NAME)
    G = pd.DataFrame(D).groupby(unit).sum().to_numpy(); b = boot(G, np.random.default_rng(10))
    c, sm = b[:, :k] / b[:, k:2 * k], b[:, 2 * k:3 * k] / b[:, 3 * k:4 * k]; var, tot = b[:, -3] / b[:, -1], b[:, -2] / b[:, -1]
    share = dict(question_and_outcome=1 - var / tot, trait=c[:, 6] / tot, drift=(c[:, 3] - c[:, 6]) / tot, session=(c[:, 1] - c[:, 3]) / tot, carry_over=(c[:, 0] - c[:, 1]) / tot, unique=(var - c[:, 0]) / tot)
    return dict(learners=int(use.sum()), curve_other={n: summary(c[:, i]) for i, n in enumerate(NAME)}, curve_same={n: summary(sm[:, i]) for i, n in enumerate(NAME)},
                share={n: summary(100 * x) for n, x in share.items()}, topic_specific_7_30d=summary(100 * (sm[:, 4] - c[:, 4]) / tot),
                contrasts=dict(trait_minus_question=summary(100 * (share["trait"] - share["question_and_outcome"])), trait_vs_all_states=summary(100 * (share["trait"] - share["drift"] - share["session"] - share["carry_over"]))))


def auc_within(y, s, g):
    """AUROC per learner (mid-ranks), and its number of right-wrong pairs."""
    d = pd.DataFrame(dict(y=y, s=s, g=g)); r = d.groupby("g").s.rank(); n1 = d.groupby("g").y.sum(); n = d.groupby("g").size(); R = (r * d.y).groupby(d.g).sum(); n0 = n - n1
    return ((R - n1 * (n1 + 1) / 2) / (n1 * n0)).where((n1 > 0) & (n0 > 0))


def reading(ref, f, pr, pf):
    """Does knowing a learner's usual rating make this rating say more about whether the answer is right?"""
    from scipy.stats import rankdata
    out = {}; A, T = (t.assign(expect=p).loc[t.n_rated >= 5] for t, p in ((ref, pr), (f, pf)))
    base = ["diff", "local", "ability"]; sets = dict(none=base, raw=base + ["rating"], relative=base + ["rating", "prev_mean"])
    y = T.correct.to_numpy(float); L = {}
    for k, c in sets.items():
        p = LogisticRegression(C=100, max_iter=500).fit(A[c], A.correct).predict_proba(T[c])[:, 1]; L[k] = (y - p) ** 2
    simple = dict(raw=T.rating.to_numpy(), relative=(T.rating - T.prev_mean).to_numpy())
    # pooled AUROC of the bare rating, before and after subtracting the learner's usual level; learners resampled by unit
    U, rng = pd.factorize(T.unit)[0], np.random.default_rng(11); m = U.max() + 1; val = {k: [] for k in simple}
    order = {k: np.unique(np.round(v, 4), return_inverse=True)[1] for k, v in simple.items()}
    for d in range(301):
        w = (np.bincount(rng.integers(0, m, m), minlength=m)[U] if d else np.ones(len(U))).astype(float)
        for k, o in order.items():
            a, b = np.bincount(o, w * y), np.bincount(o, w * (1 - y)); val[k].append(((np.cumsum(b) - b / 2) * a).sum() / (a.sum() * b.sum()))
    v = {k: np.array(x) for k, x in val.items()}
    S = boot(pd.DataFrame(np.column_stack([*L.values(), np.ones(len(T))])).groupby(U).sum().to_numpy(), np.random.default_rng(11)); br = {k: 1000 * S[:, i] / S[:, -1] for i, k in enumerate(L)}
    return dict(n=len(T), learners=int(T.user.nunique()), auroc={k: summary(x) for k, x in v.items()}, auroc_gain=summary(v["relative"] - v["raw"]), brier={k: summary(x) for k, x in br.items()},
                brier_raw_vs_none=summary(br["raw"] - br["none"]), brier_relative_vs_raw=summary(br["relative"] - br["raw"]))


def main(part):
    ref = load("used"); f = ref if part == "used" else load("outside"); assert part == "used" or not set(ref.user) & set(f.user)
    e, p = clean(ref, f, part == "used"); ref_p = clean(ref, ref, True)[1] if part != "used" else p
    out = dict(n=len(f), learners=int(f.user.nunique()), components=components(f, e, None))
    X = np.column_stack([np.ones(len(ref)), ref[PERF].to_numpy(float)]); er = e if part == "used" else clean(ref, ref, True)[0]
    bp = ols(X, er, np.ones(len(ref))); e2 = e - np.column_stack([np.ones(len(f)), f[PERF].to_numpy(float)]) @ bp
    out["components_performance_removed"] = components(f, e2, None); out["reading"] = reading(ref, f, ref_p, p)
    if part == "outside": (ROOT / "results/timescales.json").write_text(json.dumps(out, indent=1))
    def show(d, pre=""):
        for k, v in d.items():
            if isinstance(v, dict): print(pre + k); show(v, pre + "   ")
            else: print(pre + k, [round(x, 4) for x in v] if isinstance(v, list) else v)
    show(out)


if __name__ == "__main__": main(sys.argv[1])
