"""What are confidence ratings made of, across the Confidence Database?

python study/run.py <unzipped database folder> <development|confirmation>     -> study/<part>.csv, study/<part>_summary.json
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent / "src")]
from confparts import Scale, decompose, reading
from load import load, points

FAR = 1e6          # sessions are placed this far apart on the trial axis
SESSIONS = Scale((1, 2, 5, 10, 25, 50, 100, FAR / 2), (0, 3, 6, 7), ("carry_over", "drift", "session", "stable"),
                 ("1", "2-4", "5-9", "10-24", "25-49", "50-99", "100+", "other session"))


def evidence(d): return [c for c in d if c.startswith("ev_")] + (["correct"] if d.correct.notna().any() else [])


def one(a):
    folder, r = a; d = load(Path(folder) / "Confidence Database" / f"data_{r['name']}.csv", points(r["scale"])); ev = evidence(d); d = d.dropna(subset=ev)
    out = dict(name=r["name"], lab=r["lab"], domain=r["domain"], levels=r["levels"])
    def add(res, pre=""):
        for k, v in res.shares.iterrows(): out[pre + k], out[pre + k + "_se"] = v.share, v.se
    try:
        m = decompose(d, "person", "y", "trial", ev); add(m); out |= dict(people=m.n_people, ratings=m.n_ratings)
        out |= {f"rel{n}": m.reliability(n) for n in (10, 25, 50, 100, 200, 400)}; out |= {f"c{k}": 100 * v / m.total_variance for k, v in zip(m.curve.index, m.curve.covariance)}
        if "correct" in ev: add(decompose(d, "person", "y", "trial", ["correct"]), "simple_")
        # forecast against fact: does a person's mean of their first n ratings agree with that of their last n?
        for n in (10, 25, 50):
            g = d.groupby("person").y; out[f"seen{n}"] = g.apply(lambda v: v.iloc[:n].mean()).corr(g.apply(lambda v: v.iloc[-n:].mean()))
        # ratings cleaned with each person's own evidence slopes, so that personal reactions to conditions cannot pass for drift
        if "correct" in ev:
            X = pd.get_dummies(d[ev], columns=[c for c in ev if not pd.api.types.is_numeric_dtype(d[c])], drop_first=True).to_numpy(float); e = np.zeros(len(d))
            for i in d.groupby("person").indices.values():
                x = X[i] - X[i].mean(0); y = d.y.to_numpy()[i]; e[i] = y - x @ np.linalg.lstsq(x, y - y.mean(), rcond=1e-8)[0]
            add(decompose(d.assign(e=e - e.mean()), "person", "y", "trial", residual="e"), "own_")
        if d.correct.notna().any():
            g = reading(d, "person", "y", "correct"); out |= dict(auc_raw=g.auroc["raw"], auc_relative=g.auroc["relative"], gain=g.auroc["gain"], gain_se=g.se["gain"])
            p = d.groupby("person")[["y", "correct"]].mean(); out |= dict(r_level_accuracy=p.y.corr(p.correct), sd_accuracy=p.correct.std())
        if "session" in d:
            s = d.groupby("person").session.transform(lambda x: pd.factorize(x)[0]); q = d.assign(when=d.trial + FAR * s)
            m = decompose(q, "person", "y", "when", ev, scale=SESSIONS); add(m, "multi_"); out["multi_people"] = m.n_people
    except ValueError as x: out["error"] = str(x)
    return out


def pool(d, col, se=None):
    """Plain mean over datasets with uncertainty over labs, whose datasets are not independent.

    Not weighted by precision: small shares have small errors, so weighting would pull the mean down.
    """
    se = se or col + "_se"; d = d[[col, "lab"] + ([se] if se in d else [])].dropna(); y = d[col].to_numpy(); g = d.groupby("lab")[col].agg(["sum", "count"]).to_numpy(); n = len(g)
    J = (g[:, 0].sum() - g[:, 0]) / (g[:, 1].sum() - g[:, 1]); s = np.sqrt((n - 1) / n * ((J - J.mean()) ** 2).sum()); t = stats.t.ppf(.975, n - 1); noise = (d[se] ** 2).mean() if se in d else 0
    return dict(mean=y.mean(), low=y.mean() - t * s, high=y.mean() + t * s, sd_between=np.sqrt(max(0, y.var(ddof=1) - noise)), p10=np.quantile(y, .1), p90=np.quantile(y, .9), datasets=len(d), labs=n)


PARTS = ["evidence", "stable", "drift", "carry_over", "remainder"]
def summarise(d):
    d = d.assign(carry_over_minus_drift=d.carry_over - d.drift, carry_over_minus_drift_se=0., **{f"forecast_error{n}": d[f"seen{n}"] - d[f"rel{n}"] for n in (10, 25, 50)})
    d = d.assign(person_minus_evidence=d.stable + d.drift - d.evidence, person_minus_evidence_se=np.sqrt(d.stable_se ** 2 + d.drift_se ** 2 + d.evidence_se ** 2))
    out = {k: pool(d, k) for k in PARTS + ["person_minus_evidence"] + ["simple_" + k for k in PARTS] + ["own_" + k for k in PARTS[1:]] + ["gain", "carry_over_minus_drift"] + [f"{a}{n}" for a in ("rel", "seen", "forecast_error") for n in (10, 25, 50)] + ["rel100", "rel200", "rel400"]}
    for g, q in d.groupby("domain"):
        if q.lab.nunique() > 2: out |= {f"{k} [{g}]": pool(q, k) for k in PARTS + ["gain"]}
    k = d[["r_level_accuracy", "gain", "lab"]].dropna(); L = k.lab.unique(); rng = np.random.default_rng(0); gr = {l: q for l, q in k.groupby("lab")}
    f = lambda q: [q.r_level_accuracy.corr(q.gain, method="spearman"), *np.polyfit(q.r_level_accuracy, q.gain, 1)]
    B = np.array([[*(v := f(pd.concat([gr[l] for l in rng.choice(L, len(L))]))), -v[2] / v[1]] for _ in range(2000)]); out["gain_by_r"] = dict(columns=["spearman", "slope", "intercept", "break_even_r"], estimate=[*(v := f(k)), -v[2] / v[1]], low=np.percentile(B, 2.5, 0).tolist(), high=np.percentile(B, 97.5, 0).tolist())
    q = d[["rel25", "seen25"]].dropna(); out["forecast_vs_seen25"] = dict(correlation=q.corr().iloc[0, 1], datasets=len(q))
    return out


if __name__ == "__main__":
    folder, part = sys.argv[1:]; t = pd.read_csv(HERE / "datasets.csv"); t = t[t.part == part].sort_values("people", ascending=False)
    with Pool(4) as p: d = pd.DataFrame(p.map(one, [(folder, r) for r in t.to_dict("records")], chunksize=1)).sort_values("name")
    d.round(5).to_csv(HERE / f"{part}.csv", index=False); s = summarise(d[d.get("error", pd.Series(np.nan, d.index)).isna()]); (HERE / f"{part}_summary.json").write_text(json.dumps(s, indent=1))
    for k, v in s.items(): print(f"{k:30s}", {a: np.round(b, 3).tolist() if isinstance(b, list) else round(float(b), 3) for a, b in v.items() if a != "columns"})
    if "error" in d: print(d[d.error.notna()][["name", "error"]].to_string())
