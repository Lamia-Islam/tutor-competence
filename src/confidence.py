"""Part 6 of PROTOCOL.md: where does a learner's confidence rating come from? (Eedi)

python src/confidence.py features <dev|test>   build one line per rated answer -> data/runs/conf_<part>.pkl
python src/confidence.py score <dev|test>      models and tests; dev is cross-validated by class block,
                                               test uses weights frozen on dev and writes results/confidence.json and .md

Every feature uses answers from strictly earlier minutes only (order within a minute is not recorded), apart from the
rated question itself. BKT and question difficulty come from development learners who never rated an answer.
"""
import json, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import bkt
from data import ROOT
from replicate import logit

RUNS, B, WIN = ROOT / "data/runs", 2000, 20
MAXFIT, MAXLEN, ITEM, SKILL, PRIOR = 1500, 50, 10, 20, 3.0
QUESTION = ["correct", "diff", "correct_diff"]
MODELS = dict(question=QUESTION, local=QUESTION + ["local"], globl=QUESTION + ["ability"], both=QUESTION + ["local", "ability"],
              habit=QUESTION + ["prev_mean", "prev_last"], all=QUESTION + ["local", "ability", "prev_mean", "prev_last"])


def fit_skill(a):
    s, seqs = a
    return s, bkt.fit(seqs)


def reference():
    """BKT per topic and smoothed question success rates, from development learners without any rating."""
    d = pd.read_csv(ROOT / "data/raw/eedi.csv")
    d = d[~d.user.isin(d.user[d.rating.notna()])]
    m = d.correct.mean()
    g = d.groupby("skill").correct.agg(["sum", "count"]); skill = (g["sum"] + SKILL * m) / (g["count"] + SKILL)
    q = d.groupby(["skill", "question"]).correct.agg(["sum", "count"]).reset_index()
    item = ((q["sum"] + ITEM * q.skill.map(skill)) / (q["count"] + ITEM)).set_axis(q.question)
    rng, jobs = np.random.default_rng(0), []
    for s, x in d.groupby("skill"):
        u = x.user.unique()
        if len(u) < 50: continue
        x = x[x.user.isin(rng.choice(u, min(len(u), MAXFIT), replace=False))]
        jobs.append((s, [v.to_numpy()[:MAXLEN] for _, v in x.groupby("user").correct]))
    with ProcessPoolExecutor(4) as ex: par = dict(ex.map(fit_skill, jobs, chunksize=4))
    return m, skill, item, par


def earlier(d, keys, cols):
    """Sums of cols over the learner's rows (within keys) from strictly earlier minutes."""
    c = d.groupby(keys)[cols].cumsum() - d[cols]
    return c.groupby([d[k] for k in keys] + [d.minute]).transform("first")


def features(part):
    ref = RUNS / "conf_reference.pkl"
    if not ref.exists(): RUNS.mkdir(parents=True, exist_ok=True); pickle.dump(reference(), open(ref, "wb"))
    m, skill, item, par = pickle.load(open(ref, "rb"))
    d = pd.read_csv(ROOT / f"data/raw/eedi{dict(dev='', test='_rest', outside='_outside')[part]}.csv")
    d = d[d.user.isin(d.user[d.rating.notna()])].reset_index(drop=True)       # already in time order within learner
    known = d.question.isin(item.index)
    p = d.question.map(item).fillna(d.skill.map(skill)).fillna(m).to_numpy()
    d["r"], d["v"], d["one"] = d.correct - p, p * (1 - p), 1.0
    d["rated"], d["rate0"] = d.rating.notna().astype(float), d.rating.fillna(0) / 100
    al, own = earlier(d, ["user"], ["r", "v", "one", "rated", "rate0"]), earlier(d, ["user", "skill"], ["r", "v", "one"])
    f = d[["user", "cls", "school", "skill", "question", "minute", "correct"]].copy()
    f["known"], f["rating"], f["diff"] = known, d.rating / 100, logit(p)
    f["ability"] = (al.r - own.r) / (al.v - own.v + PRIOR)
    f["n_other"], f["n_own"], f["n_rated"] = al.one - own.one, own.one, al.rated
    f["prev_mean"] = al.rate0 / al.rated.clip(lower=1)
    last = d.assign(x=d.rating / 100).groupby(["user", "minute"]).x.last().groupby("user").ffill().groupby("user").shift()
    f["prev_last"] = last.reindex(pd.MultiIndex.from_frame(d[["user", "minute"]])).to_numpy()
    # BKT prediction for the topic, from earlier minutes
    f["local"] = np.nan
    for s, ix in d.groupby("skill").indices.items():
        if s not in par: continue
        x = d.iloc[ix]; new = (x.user.ne(x.user.shift())).to_numpy(); sid = np.cumsum(new) - 1; pos = x.groupby("user").cumcount().to_numpy()
        n = np.bincount(sid); y = x.correct.to_numpy().astype(float); P = np.empty(len(x))
        long = np.argsort(-n, kind="stable"); rank = np.empty(len(n), int); rank[long] = np.arange(len(n))
        L0, t, g, sl = par[s]; L = np.full(len(n), L0); order = np.lexsort((rank[sid], pos)); at = 0
        for j in range(n.max()):                                             # one step for every sequence still running
            k = order[at: at + (n > j).sum()]; at += len(k); i = sid[k]
            q = L[i] * (1 - sl) + (1 - L[i]) * g; P[k] = q
            post = np.where(y[k] == 1, L[i] * (1 - sl) / q, L[i] * sl / (1 - q)); L[i] = post + (1 - post) * t
        P = pd.Series(P).groupby([x.user.to_numpy(), x.minute.to_numpy()]).transform("first")
        f.iloc[ix, f.columns.get_loc("local")] = logit(P.to_numpy())
    # accuracy against difficulty in the WIN answers in other topics just before and just after, for topics met for the first time
    f["before"] = f["after"] = np.nan
    first = np.flatnonzero((f.n_own == 0) & f.rating.notna())
    U, S, T, R = d.user.to_numpy(), pd.factorize(d.skill)[0], d.minute.to_numpy(), d.r.to_numpy()
    start = np.r_[0, np.flatnonzero(U[1:] != U[:-1]) + 1]; end = np.r_[start[1:], len(U)]; w = np.searchsorted(start, first, "right") - 1
    bef, aft = np.full(len(first), np.nan), np.full(len(first), np.nan)
    for n, (i, a, b) in enumerate(zip(first, start[w], end[w])):
        lo, hi = a + np.searchsorted(T[a:b], T[i], "left"), a + np.searchsorted(T[a:b], T[i], "right")
        if lo - a >= WIN and b - hi >= WIN:
            r = R[hi: b][S[hi: b] != S[i]]
            if len(r) >= WIN: bef[n], aft[n] = R[lo - WIN: lo].mean(), r[:WIN].mean()
    f.iloc[first, f.columns.get_loc("before")] = bef; f.iloc[first, f.columns.get_loc("after")] = aft
    f["correct_diff"] = f.correct * f["diff"]
    RUNS.mkdir(parents=True, exist_ok=True)
    f = f[f.rating.notna() & f.known].drop(columns="known").reset_index(drop=True); f.to_pickle(RUNS / f"conf_{part}.pkl")
    print(part, len(f), f.user.nunique(), f.cls.nunique())


def ols(X, y, w):
    W = X * w[:, None]
    return np.linalg.solve(W.T @ X + 1e-9 * np.eye(X.shape[1]), W.T @ y)


def design(g, cols):
    return np.column_stack([np.ones(len(g)), g[cols].to_numpy(float)])


def boot(num, rng):
    """Class-resampled sums of per-class rows (first draw is the full sample)."""
    ix = rng.integers(0, len(num), (B, len(num)))
    return np.concatenate([num.sum(0)[None], np.stack([num[i].sum(0) for i in ix])])


def by_class(cls, A):
    return pd.DataFrame(A.reshape(len(A), -1)).groupby(np.asarray(cls)).sum().to_numpy().reshape((-1,) + A.shape[1:])


def summary(x):
    return [float(x[0])] + [float(q) for q in np.percentile(x[1:], [2.5, 97.5])]


def r2(dev, g, frozen, equal):
    """Share of rating variance explained by each model, and gains between models."""
    wt = lambda t: (1 / t.groupby("user").user.transform("size")).to_numpy() if equal else np.ones(len(t))
    w, y, cols = wt(g), g.rating.to_numpy(), []
    for m in MODELS.values():
        X = design(g, m)
        if frozen: p = X @ ols(design(dev, m), dev.rating.to_numpy(), wt(dev))
        else:
            p, s = np.empty(len(g)), g.school.to_numpy()
            for k in range(5): p[s == k] = X[s == k] @ ols(X[s != k], y[s != k], w[s != k])
        cols.append(w * (y - p) ** 2)
    b = boot(by_class(g.cls, np.column_stack(cols + [w, w * y, w * y * y])), np.random.default_rng(6))
    var = b[:, -1] - b[:, -2] ** 2 / b[:, -3]
    R = {n: 100 * (1 - b[:, i] / var) for i, n in enumerate(MODELS)}
    gain = dict(local_beyond_global=R["both"] - R["globl"], global_beyond_local=R["both"] - R["local"],
                habit_minus_both=R["habit"] - R["both"], performance_beyond_habit=R["all"] - R["habit"])
    return dict(n=len(g), learners=int(g.user.nunique()), classes=int(g.cls.nunique()), r2={k: summary(v) for k, v in R.items()}, gain={k: summary(v) for k, v in gain.items()})


def slopes(cls, X, y):
    """Bootstrapped least squares from per-class cross-products."""
    A, c = X[:, :, None] * X[:, None, :], X * y[:, None]
    s = boot(by_class(cls, np.concatenate([A, c[:, :, None]], 2)), np.random.default_rng(6))
    return np.linalg.solve(s[:, :, :-1], s[:, :, -1:])[..., 0]


def tests(f):
    out = {}
    # weight on own record relative to question difficulty, in confidence and in actual success, topics met for the first time
    g = f[(f.n_own == 0) & (f.n_other >= 10)]; X = design(g, ["diff", "ability"])
    a, b = slopes(g.cls, X, g.rating.to_numpy()), slopes(g.cls, X, g.correct.to_numpy(float))
    out["reliance"] = dict(n=len(g), confidence=summary(a[:, 2] / a[:, 1]), success=summary(b[:, 2] / b[:, 1]), difference=summary(a[:, 2] / a[:, 1] - b[:, 2] / b[:, 1]))
    # within learner: recent past against near future performance in other topics
    c = ["correct", "diff", "correct_diff", "before", "after"]
    h = f[f.before.notna()]; h = h[h.groupby("user").user.transform("size") >= 2]
    D = h[c + ["rating"]] - h.groupby("user")[c + ["rating"]].transform("mean")
    k = slopes(h.cls, D[c].to_numpy(), D.rating.to_numpy())
    out["time"] = dict(n=len(h), learners=int(h.user.nunique()), before=summary(k[:, 3]), after=summary(k[:, 4]), difference=summary(k[:, 3] - k[:, 4]))
    return out


def score(part):
    dev = pd.read_pickle(RUNS / "conf_dev.pkl"); f = dev if part == "dev" else pd.read_pickle(RUNS / "conf_test.pkl")
    assert part == "dev" or not set(dev.user) & set(f.user)
    base = lambda t: t[(t.n_other >= 10) & (t.n_rated >= 3) & t.local.notna()]
    sets = dict(practised=lambda t: base(t)[base(t).n_own >= 1], new_topic=lambda t: base(t)[base(t).n_own == 0])
    out = {f"{n}{'' if e else '_per_answer'}": r2(q(dev), q(f), part == "test", e) for n, q in sets.items() for e in (True, False)} | tests(f)
    lo, g = lambda x: x[1] > 0, {k: v["gain"] for k, v in out.items() if "gain" in v}
    pair = lambda k: lo(g["practised"][k]) and lo(g["new_topic"][k])
    out["supported"] = dict(M1=lo(g["new_topic"]["global_beyond_local"]), M2=lo(g["practised"]["local_beyond_global"]), M3=pair("habit_minus_both"),
                            M4=pair("performance_beyond_habit"), M5=lo(out["time"]["difference"]), M6=lo(out["reliance"]["difference"]))
    c = lambda x, d=2: f"{x[0]:.{d}f} [{x[1]:.{d}f}, {x[2]:.{d}f}]"
    cols = [k for k in out if "r2" in out[k] if isinstance(out[k], dict)]
    L = ["| Rating variance explained, % | " + " | ".join(k.replace("_", " ") for k in cols) + " |", "|---" * (len(cols) + 1) + "|",
         "| Ratings / learners / classes | " + " | ".join(f"{out[k]['n']} / {out[k]['learners']} / {out[k]['classes']}" for k in cols) + " |"]
    L += [f"| {'global' if m == 'globl' else m} | " + " | ".join(c(out[k]["r2"][m]) for k in cols) + " |" for m in MODELS]
    L += [f"| Gain: {m.replace('_', ' ')} | " + " | ".join(c(out[k]["gain"][m]) for k in cols) + " |" for m in g["practised"]]
    t, r = out["time"], out["reliance"]
    L += ["", "| Within learner, new topics | Slope |", "|---|---|"] + [f"| {n} | {c(t[k], 3)} |" for n, k in (("20 answers before", "before"), ("20 answers after", "after"), ("Before − after (M5)", "difference"))]
    L += ["", "| Weight on own record relative to difficulty | Ratio |", "|---|---|"] + [f"| {n} | {c(r[k])} |" for n, k in (("In confidence", "confidence"), ("In success", "success"), ("Difference (M6)", "difference"))]
    L += ["", "Supported: " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in out["supported"].items())]
    if part == "test":
        (ROOT / "results/confidence.json").write_text(json.dumps(out, indent=1)); (ROOT / "results/confidence.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "features": features(sys.argv[2])
    else: score(sys.argv[2])
