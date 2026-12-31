"""Exploratory follow-up to Part 6: do results a learner has just had shape their confidence, beyond their current skill?

python src/confidence_time.py lags <used|outside>    results in the hour before and after every rated answer -> data/runs/time_<part>.pkl
python src/confidence_time.py simulate               does the index stay at zero for learners who only read off their skill?
python src/confidence_time.py score <used|outside>   the tests; outside writes results/confidence_time.json and .md

Index: slope of the rating on past results / slope of correctness on past results, minus the same ratio for future results.
Skill that changes over time moves both slopes of a pair together, so the index is zero if the rating only reflects skill.
It is not zero if confidence grows with familiarity, so the cleaner test is first_two(): the first two answers ever in a topic.
"""
import json, pickle, sys
import numba as nb, numpy as np, pandas as pd
import confidence as c
from data import ROOT
from replicate import logit

RUNS, HOUR, WEEK = c.RUNS, 60.0, 10080.0
TOPIC, SPAN = ["same", "other"], ["hour", "week"]


@nb.njit
def lags(start, end, T, K, R, rated):
    """Per rated answer: sum and number of results by topic (same, other), side (past, future), span (1-59 min, 1 h to 7 days)."""
    out = np.zeros((len(T), 2, 2, 2, 2))
    for a, b in zip(start, end):
        for i in range(a, b):
            if not rated[i]: continue
            for side in (0, 1):
                j = i - 1 if side == 0 else i + 1
                while a <= j < b:
                    dt = abs(T[i] - T[j])
                    if dt >= WEEK: break
                    if dt >= 1:
                        o, q = int(K[i] != K[j]), int(dt >= HOUR)
                        out[i, o, side, q, 0] += R[j]; out[i, o, side, q, 1] += 1
                    j += -1 if side == 0 else 1
    return out


def bounds(u):
    s = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    return s, np.r_[s[1:], len(u)]


def read(name):
    d = pd.read_csv(ROOT / f"data/raw/eedi{name}.csv")
    return d[d.user.isin(d.user[d.rating.notna()])].reset_index(drop=True)


def minutes(d):
    return d.minute.to_numpy() / (6e10 if d.minute.iloc[0] > 1e17 else 6e7)


def build(part):
    ref = RUNS / "conf_reference.pkl"
    if not ref.exists(): pickle.dump(c.reference(), open(ref, "wb"))
    m, skill, item, _ = pickle.load(open(ref, "rb"))
    d = pd.concat([read(""), read("_rest")], ignore_index=True) if part == "used" else read("_outside")
    known = d.question.isin(item.index).to_numpy()
    p = d.question.map(item).fillna(d.skill.map(skill)).fillna(m).to_numpy()
    s, e = bounds(d.user.to_numpy()); rated = d.rating.notna().to_numpy()
    o = lags(s, e, minutes(d), pd.factorize(d.skill)[0], (d.correct - p).to_numpy(), rated)
    k = rated & known
    size = d.groupby("cls").user.transform("nunique")
    unit = np.where(size > 60, "u" + d.user.astype(str), "g" + d.cls.astype(str))
    f = pd.DataFrame(dict(user=d.user[k], unit=pd.factorize(unit)[0][k], correct=d.correct[k].astype(float), rating=d.rating[k] / 100, diff=logit(p[k])))
    x = pairs(d.assign(unit=pd.factorize(unit)[0], known=known), p); x.to_pickle(RUNS / f"pairs_{part}.pkl")
    pickle.dump((f.reset_index(drop=True), o[k]), open(RUNS / f"time_{part}.pkl", "wb")); print(part, len(f), f.user.nunique(), f.unit.nunique(), "pairs", len(x))


def slopes(unit, X, Y):
    od = np.argsort(unit, kind="stable"); X, Y = X[od], Y[od]; s, e = bounds(unit[od])
    M = np.stack([np.column_stack([X[i:j].T @ X[i:j], X[i:j].T @ Y[i:j]]) for i, j in zip(s, e)])
    t = c.boot(M, np.random.default_rng(7)); k = X.shape[1]
    return np.linalg.solve(t[:, :, :k] + 1e-6 * np.eye(k), t[:, :, k:])


def analyse(f, o, keep=None):
    """Within learner: rating and correctness on past and future results, with difficulty, numbers of answers and other spans held constant."""
    if keep is not None: f, o = f[keep], o[keep]
    n = f.groupby("user").user.transform("size").to_numpy() >= 2; f, o = f[n], o[n]
    u = pd.factorize(f.user)[0]; size = np.bincount(u); flat = lambda a: a.reshape(len(f), -1)
    A = np.column_stack([flat(o[..., 0] / (o[..., 1] + 3)), f["diff"], flat(np.log1p(o[..., 1])), f.rating, f.correct])
    A = A - np.column_stack([np.bincount(u, a) / size for a in A.T])[u]
    b = slopes(f.unit.to_numpy(), A[:, :-2], A[:, -2:])[:, :8].reshape(-1, 2, 2, 2, 2)       # draw, topic, side, span, outcome
    out = dict(n=len(f), learners=len(size), units=int(f.unit.nunique()))
    for t, name in enumerate(TOPIC):
        (rp, cp), (rf, cf) = b[:, t, 0, 0].T, b[:, t, 1, 0].T
        out[name] = {k: c.summary(v) for k, v in dict(rating_past=rp, rating_future=rf, correct_past=cp, correct_future=cf, rating_gap=rp - rf, correct_gap=cp - cf, index=rp / cp - rf / cf).items()}
    return out


def balanced(o, t):
    p, q = o[:, t, 0, 0, 1], o[:, t, 1, 0, 1]
    return (p >= 2) & (q >= 2) & (np.maximum(p, q) <= 1.5 * np.minimum(p, q))


@nb.njit
def simulate(start, end, T, K, P, practice, familiar, update, seed):
    """Answers and ratings on the real timetable. Skill = learner + topic + drifting state + practice; rating = skill + update from results."""
    np.random.seed(seed); n = len(T); y, r = np.zeros(n), np.zeros(n); top = np.zeros(K.max() + 1); did = np.zeros(K.max() + 1); seen = np.zeros(K.max() + 1); when = np.zeros(K.max() + 1)
    for a, b in zip(start, end):
        u, tr, st = np.random.normal(0, .7), np.random.normal(0, .6), np.random.normal(0, .5)
        gain = practice * np.random.exponential(1.0)                          # learners differ in how fast they improve
        for i in range(b - 1, a - 1, -1): top[K[i]] = np.random.normal(0, .5); did[K[i]] = 0; seen[K[i]] = 0; when[K[i]] = T[i]
        for i in range(a, b):
            if i > a:
                h = np.exp(-(T[i] - T[i - 1]) / 120); st = st * h + np.random.normal(0, .5) * np.sqrt(1 - h * h)
            k = K[i]; seen[k] *= np.exp(-(T[i] - when[k]) / HOUR); when[k] = T[i]
            up = gain * did[k] / (did[k] + 3); z = u + top[k] + st + up
            y[i] = np.random.random() < 1 / (1 + np.exp(-(P[i] + z)))
            r[i] = .75 + .05 * P[i] + .06 * (z + familiar * up) + .2 * tr + update * seen[k] + np.random.normal(0, .2)
            did[k] += 1; seen[k] += y[i] - 1 / (1 + np.exp(-P[i]))
    return y, r


def pairs(d, p):
    """First two answers ever in a topic, in different minutes less than an hour apart, both rated."""
    T = minutes(d); f = pd.DataFrame(dict(user=d.user, sk=pd.factorize(d.skill)[0], t=T, y=d.correct.astype(float), r=d.rating / 100, p=p, unit=d.unit, known=d.known))
    g = f.groupby(["user", "sk"]); f["k"] = g.cumcount()
    a, b, z = (f[f.k == i].set_index(["user", "sk"]) for i in (0, 1, 2))
    x = a.join(b, lsuffix="1", rsuffix="2", how="inner").join(z.t.rename("t3"))
    x = x[(x.t2 > x.t1) & (x.t2 - x.t1 < HOUR) & ~(x.t3 <= x.t2) & x.r1.notna() & x.r2.notna() & x.known1 & x.known2].reset_index()
    return x[x.groupby("user").sk.transform("size") >= 2]


def first_two(x):
    """Within learner: result 1 on rating 2 against its mirror image, result 2 on rating 1. Own result and both difficulties held constant."""
    A = np.column_stack([x.y1 - x.p1, x.y2 - x.p2, logit(x.p1), logit(x.p2), x.r1, x.r2]); u = pd.factorize(x.user)[0]; n = np.bincount(u)
    A = A - np.column_stack([np.bincount(u, a) / n for a in A.T])[u]
    b = slopes(x.unit1.to_numpy(), A[:, :4], A[:, 4:])
    fw, bw, o1, o2 = b[:, 0, 1], b[:, 1, 0], b[:, 0, 0], b[:, 1, 1]
    return dict(n=len(x), learners=len(n), units=int(x.unit1.nunique()), forward=c.summary(fw), backward=c.summary(bw), gap=c.summary(fw - bw), own1=c.summary(o1), own2=c.summary(o2), scaled_gap=c.summary(fw / o2 - bw / o1))


def run_simulation():
    m, skill, item, _ = pickle.load(open(RUNS / "conf_reference.pkl", "rb")); d = read("")
    p = d.question.map(item).fillna(d.skill.map(skill)).fillna(m).to_numpy(); K = pd.factorize(d.skill)[0]; s, e = bounds(d.user.to_numpy()); T = minutes(d); rated = d.rating.notna().to_numpy(); out = {}
    base = np.log(p / (1 - p)); c.B = 200
    for name, practice, familiar, update in (("reads_skill", 0, 0, 0), ("reads_skill_practice", 1, 0, 0), ("feels_familiar", 1, 2, 0), ("updates_weakly", 1, 0, .01), ("updates", 1, 0, .03)):
        v = []
        for seed in range(8):
            y, r = simulate(s, e, T, K, base, practice, familiar, update, seed)
            o = lags(s, e, T, K, y - p, rated)
            f = pd.DataFrame(dict(user=d.user, unit=d.cls, correct=y, rating=r, diff=base))[rated].reset_index(drop=True)
            a = analyse(f, o[rated]); w = first_two(pairs(d.assign(correct=y, rating=100 * np.where(rated, r, np.nan), unit=d.cls, known=True), p))
            v.append([a[t][q][0] for t in TOPIC for q in ("index", "rating_gap", "correct_gap")] + [w["gap"][0], w["scaled_gap"][0]])
        v = np.array(v); out[name] = {f"{t}_{q}": [float(v[:, i].mean()), float(v[:, i].std(ddof=1) / 8 ** .5)] for i, (t, q) in enumerate((t, q) for t in TOPIC + [""] for q in (("index", "rating_gap", "correct_gap") if t else ("first_two_gap", "first_two_scaled")))}
        print(name, {k: [round(x, 3) for x in z] for k, z in out[name].items()})
    (ROOT / "results/confidence_time_simulation.json").write_text(json.dumps(out, indent=1))


def score(part):
    f, o = pickle.load(open(RUNS / f"time_{part}.pkl", "rb"))
    out = dict(all=analyse(f, o), balanced_same=analyse(f, o, balanced(o, 0)), balanced_other=analyse(f, o, balanced(o, 1)))
    lo = lambda x: x[1] > 0
    out["supported"] = dict(T1=lo(out["all"]["same"]["index"]), T2=lo(out["balanced_same"]["same"]["index"]), T3=lo(out["all"]["other"]["index"]), T4=lo(out["balanced_other"]["other"]["index"]))
    s = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    rows = [("Same topic, all", "all", "same"), ("Same topic, equal numbers", "balanced_same", "same"), ("Other topics, all", "all", "other"), ("Other topics, equal numbers", "balanced_other", "other")]
    L = ["| Results within the hour | Ratings / learners | Rating: past | Rating: future | Correct: past | Correct: future | Index |", "|---" * 7 + "|"]
    L += [f"| {n} | {out[a]['n']} / {out[a]['learners']} | " + " | ".join(s(out[a][t][k]) for k in ("rating_past", "rating_future", "correct_past", "correct_future", "index")) + " |" for n, a, t in rows]
    L += ["", "Supported: " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in out["supported"].items())]
    if part == "outside":
        (ROOT / "results/confidence_time.json").write_text(json.dumps(out, indent=1)); (ROOT / "results/confidence_time.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    dict(lags=lambda: build(sys.argv[2]), simulate=run_simulation, score=lambda: score(sys.argv[2]))[sys.argv[1]]()
