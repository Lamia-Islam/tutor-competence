"""Part 5 of PROTOCOL.md: a correction that knows question difficulty and the learner's record in other topics.

python src/stronger.py predict <bkt|pfa|dkt> <seed>   fit on the Part 2 classes, predict unused Eedi learners
python src/stronger.py score <dev|new|as2009|as2017> <bkt|pfa|dkt>
python src/stronger.py                                collect, writes results/stronger.json and .md
"""
import json, pickle, sys, warnings
import numpy as np, pandas as pd
import context as c, tutors
from data import ROOT, K, folds, load

warnings.filterwarnings("ignore", category=FutureWarning)
RUNS, B, N_NEW, SIMS = ROOT / "data/runs", 1000, 15000, 20
seeds = lambda t: range(5) if t == "dkt" else [0]


def unused(skills):
    """Eedi learners in normal classes whose sequences played no part in Parts 2-4."""
    e = pd.read_csv(ROOT / "data/raw/eedi_rest.csv", usecols=["user", "cls", "skill", "correct", "rating", "question"]).assign(item=lambda x: np.arange(len(x)))
    d = e[e.skill.isin(skills)]
    g = d.groupby(["user", "skill"])
    three = g.head(K).groupby(["user", "skill"]).rating.count(); size = g.size()
    used = set(three[(three >= 3) & (size >= K + 3)].reset_index().user) | set(d[~d.duplicated(["user", "skill"]) & d.rating.notna()].user)
    free = np.setdiff1d(size[size >= K + 3].reset_index().user.unique(), list(used))
    pick = set(np.random.default_rng(2023).choice(free, min(N_NEW, len(free)), replace=False))
    e = e[e.user.isin(pick)].reset_index(drop=True); k = e.skill.isin(skills).to_numpy()
    return e, e[k].assign(sk=e.skill[k].map({s: i for i, s in enumerate(skills)}), row=np.flatnonzero(k)).reset_index(drop=True)


def predict(tutor, seed):
    old, skills, _ = load("eedi"); _, new = unused(skills)
    d = pd.concat([old, new], ignore_index=True); d["item"] = np.arange(len(d))
    tr, ev = d.iloc[:len(old)], d.iloc[len(old):]
    assert not set(tr.user) & set(ev.user) and not set(tr.cls) & set(ev.cls)
    meta, I, M = tutors.table(ev, set(ev.user))
    X = np.where(M, d.correct.to_numpy()[I], 0).astype(float)
    if tutor == "dkt": P = tutors.run_dkt(d, tr, ev, I, M, seed, simulate=False)[0]
    else: P = dict(bkt=tutors.run_bkt, pfa=tutors.run_pfa)[tutor](d, tr, meta, X, M, np.random.default_rng(0), 0)[0]
    meta["cls"] = meta.user.map(new.groupby("user").cls.first())
    pickle.dump(dict(meta=meta, X=X, P=P, M=M, rows=np.where(M, d.row.to_numpy()[I], 0)), open(RUNS / f"new_{tutor}_{seed}.pkl", "wb"))


def held_out(ds, tutor, seed, D):
    """Every fold of an earlier part: (lines of familiar learners, lines of held-out learners, their meta)."""
    d, _, sch, ev = D
    for f, s, fam in folds(d, sch):
        r = pickle.load(open(RUNS / f"{ds}_{tutor}_{f}_{seed}.pkl", "rb")); me = r["meta"]
        info = c.per_row(ev, c.rates(ev, set(d[(d.school != s) & ~d.user.isin(fam)].user)))
        m, I, M = tutors.table(d, set(me.user))
        ix = pd.Series(np.arange(len(m)), pd.MultiIndex.from_frame(m[["user", "sk"]])).loc[pd.MultiIndex.from_frame(me[["user", "sk"]])].to_numpy()
        I, M = I[ix], M[ix]; X = np.where(M, d.correct.to_numpy()[I], 0)
        assert (M == r["M"]).all() and (X == r["X"]).all()
        T = c.lines(r["X"], r["P"], M, d.row.to_numpy()[I], info)
        a = (me.split == "in_dist").to_numpy()
        yield T[a[T.i]], T[~a[T.i]], me


def tables(where, tutor, seed, D):
    if where != "new":
        out = []
        for f, (A, T, me) in enumerate(held_out("eedi" if where == "dev" else where, tutor, seed, D)):
            T = c.apply(T, c.fit(A)); unit = me.cls if where == "dev" else me.user
            out.append(T.assign(unit=unit.to_numpy()[T.i], school=me.school.to_numpy()[T.i], i=T.i + f * 10 ** 6))
        return pd.concat(out, ignore_index=True)
    A = [T.assign(i=T.i + f * 10 ** 6) for f, (_, T, _) in enumerate(held_out("eedi", tutor, seed, D))]
    m = c.fit(pd.concat(A, ignore_index=True))
    old, skills = D[0], D[1]; e, _ = unused(skills)
    ev = pd.concat([D[3], e.assign(item=e.item + 10 ** 9)], ignore_index=True)
    info = c.per_row(ev, c.rates(ev, set(old.user))).iloc[len(D[3]):].reset_index(drop=True)
    r = pickle.load(open(RUNS / f"new_{tutor}_{seed}.pkl", "rb"))
    T = c.apply(c.lines(r["X"], r["P"], r["M"], r["rows"].astype(int), info), m)
    return T.assign(unit=r["meta"].cls.to_numpy()[T.i], school="new")


def misread(T, col, rng):
    """Per sequence: misread or not, and how often chance alone would say so if these probabilities were right."""
    p = T[col].to_numpy(); u, k = np.unique(T.i, return_inverse=True)
    sd = np.sqrt(np.bincount(k, p * (1 - p)))
    z = lambda y: np.abs(np.bincount(k, y - p) / sd) > 1.645
    return z(T.y.to_numpy()).astype(float), np.mean([z(rng.random(len(p)) < p) for _ in range(SIMS)], 0)


def score(where, tutor):
    D = load("eedi" if where in ("dev", "new") else where, True)
    S = []
    for s in seeds(tutor) if where != "dev" else [0]:
        T = tables(where, tutor, s, D); rng = np.random.default_rng(8)
        g = T.groupby("i")
        q = pd.DataFrame({n: ((T.y - T[n]) ** 2 * T.w).groupby(T.i).sum() for n in ["raw"] + list(c.SETS)})
        for n in ("raw", "old", "context"): q["mis_" + n], q["chance_" + n] = misread(T, n, rng)
        S.append(q.assign(unit=g.unit.first(), school=g.school.first()))
    num = [x for x in S[0] if x not in ("unit", "school")]
    Q = S[0].copy(); Q[num] = sum(x[num] for x in S) / len(S)

    def stats(v):
        v = dict(zip(num, v.T)); ex = {n: v["mis_" + n] - v["chance_" + n] for n in ("raw", "old", "context")}
        pc = lambda a, b: 100 * (v[a] - v[b]) / v["raw"]
        return dict(brier=v["raw"], brier_context=v["context"], old_gain=pc("old", "raw"), L1=pc("context", "old"), L2=pc("context", "raw"), item_gain=pc("item", "raw"), L3=pc("context", "item"),
                    L4=pc("context", "no_tutor"), mis_raw=100 * v["mis_raw"], chance_raw=100 * v["chance_raw"], mis_context=100 * v["mis_context"], chance_context=100 * v["chance_context"],
                    excess_raw=100 * ex["raw"], excess_context=100 * ex["context"], excess_change=100 * (ex["context"] - ex["raw"]))
    s, n = Q.groupby("unit")[num].sum().to_numpy(), Q.groupby("unit").size().to_numpy()
    ix = np.random.default_rng(9).integers(0, len(n), (B, len(n)))
    pt, bs = stats(s.sum(0) / n.sum()), stats(s[ix].sum(1) / n[ix].sum(1)[:, None])
    v = {k: [float(pt[k])] + np.percentile(bs[k], [2.5, 97.5]).tolist() for k in pt}
    sch = {str(a): dict(n=len(x), old=float(100 * (x.old - x.raw).mean() / x.raw.mean()), context=float(100 * (x.context - x.raw).mean() / x.raw.mean())) for a, x in Q.groupby("school")}
    ok = dict(L1=v["L1"][2] < 0, L2=v["L2"][2] < -5, L3=v["L3"][2] < 0, L4=v["L4"][2] < 0, L5=v["excess_context"][1] > 0)
    if where.startswith("as"): ok["L6"] = all(x["context"] < min(0, x["old"]) for x in sch.values())
    r = dict(where=where, tutor=tutor, n=len(Q), units=len(n), value=v, per_school=sch, supported={k: bool(x) for k, x in ok.items()})
    json.dump(r, open(RUNS / f"stronger_{where}_{tutor}.json", "w"))
    print(where, tutor, r["n"], r["units"], {k: [round(y, 2 if k[:5] != "brier" else 4) for y in x] for k, x in v.items()}, r["supported"], flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a: dict(predict=lambda: predict(a[1], int(a[2])), score=lambda: score(a[1], a[2]))[a[0]]()
    else:
        R = [json.load(open(RUNS / f"stronger_{w}_{t}.json")) for w in ("new", "as2009", "as2017") for t in ("bkt", "pfa", "dkt")]
        votes = {k: f"{sum(r['supported'].get(k, False) for r in R)} of {sum(k in r['supported'] for r in R)}" for k in ("L1", "L2", "L3", "L4", "L5", "L6")}
        json.dump(dict(settings=R, supported=votes), open(ROOT / "results/stronger.json", "w"), indent=1)
        g = lambda r, k: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*r["value"][k]); pr = lambda r, k: f"{r['value'][k][0]:.1f}"
        L = ["Changes in % of the tutor's Brier score, 95% intervals. Negative is better.", "",
             "| Setting | Sequences | Tutor's Brier | Old correction | New correction (L2) | New vs old (L1) | Question difficulty alone | Learner information adds (L3) | Tutor adds (L4) | Misread % before (chance) | after (chance) | Excess after (L5) |", "|---" * 12 + "|"]
        for r in R:
            L.append(f"| {dict(new='Eedi, new learners', as2009='ASSISTments 2009', as2017='ASSISTments 2017')[r['where']]} {r['tutor'].upper()} | {r['n']} | {r['value']['brier'][0]:.3f} | {g(r, 'old_gain')} | {g(r, 'L2')} | {g(r, 'L1')} | {g(r, 'item_gain')} | {g(r, 'L3')} | {g(r, 'L4')} | {pr(r, 'mis_raw')} ({pr(r, 'chance_raw')}) | {pr(r, 'mis_context')} ({pr(r, 'chance_context')}) | {g(r, 'excess_context')} |")
        L += ["", "Supported: " + ", ".join(f"{k} {v}" for k, v in votes.items())]
        (ROOT / "results/stronger.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
