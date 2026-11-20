"""Turn results/sequences_full.pkl into summary numbers and the dashboard's data file."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
FLAG = 0.20
B = 500
rng = np.random.default_rng(1)
R = pd.read_pickle(ROOT / "results/sequences_full.pkl")
SCORES = {"confidence": "Model's own confidence", "evidence": "Prefix evidence (log-likelihood)"}

# per-fold label: future Brier above the in-distribution 75th percentile = "unreliable"
R["unreliable"] = False
R["calib"] = False
for f, g in R.groupby("fold"):
    q = g[g.split == "in_dist"].brier.quantile(0.75)
    R.loc[g.index, "unreliable"] = g.brier > q
    ids = g[g.split == "in_dist"].user.unique()
    cal = set(rng.choice(ids, size=len(ids) // 2, replace=False))
    R.loc[g.index, "calib"] = (g.split == "in_dist") & g.user.isin(cal)


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) > 1 else float("nan")


def boot(df, fn):
    users = df.user.unique()
    idx = {u: i for u, i in df.groupby("user").indices.items()}
    vals = []
    for _ in range(B):
        pick = rng.choice(users, size=len(users))
        sub = df.iloc[np.concatenate([idx[u] for u in pick])]
        vals.append(fn(sub))
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


new = R[R.split == "new_school"]
idt = R[(R.split == "in_dist") & ~R.calib]
out = {"n_sequences": int(len(R)), "n_learners": int(R.user.nunique()),
       "n_new_school_sequences": int(len(new)), "n_schools": int(R.heldout.nunique()),
       "skills": int(R.skill.nunique())}

# D1 detection of unreliable future predictions, D2 shift detection
out["D1"], out["D2"] = {}, {}
for s in SCORES:
    f1 = lambda df, s=s: auc(df.unreliable, -df[s])
    out["D1"][s] = {"auroc": f1(new), "ci": boot(new, f1), "auroc_in_dist": f1(idt)}
    both = pd.concat([new, idt])
    f2 = lambda df, s=s: auc(df.split == "new_school", -df[s])
    out["D2"][s] = {"auroc": f2(both)}
out["D1_per_school"] = {s: [auc(g.unreliable, -g[s]) for _, g in new.groupby("fold")] for s in SCORES}
out["D2_per_school"] = {s: [auc(g.split == "new_school", -g[s])
                            for _, g in pd.concat([new, idt]).groupby("fold")] for s in SCORES}
out["schools"] = [int(x) for x in new.groupby("fold").heldout.first()]
out["unreliable_rate"] = {"new_school": float(new.unreliable.mean()), "in_dist": float(idt.unreliable.mean())}

# G gating: threshold at 20% flag rate on calibration learners, applied elsewhere
out["G"] = {}
for s in SCORES:
    R[f"flag_{s}"] = False
    per = []
    for f, g in R.groupby("fold"):
        thr = g[g.calib][s].quantile(FLAG)
        nw, it = g[g.split == "new_school"], g[(g.split == "in_dist") & ~g.calib]
        per.append(dict(flag_new=float((nw[s] < thr).mean()), flag_in=float((it[s] < thr).mean()),
                        precision_new=float(nw[nw[s] < thr].unreliable.mean()) if (nw[s] < thr).any() else None))
        R.loc[g.index, f"flag_{s}"] = g[s] < thr
    out["G"][s] = {"target": FLAG, "per_school": per,
                   "flag_new_mean": float(np.mean([p["flag_new"] for p in per])),
                   "flag_in_mean": float(np.mean([p["flag_in"] for p in per])),
                   "precision_new": float(R[(R.split == "new_school") & R[f"flag_{s}"]].unreliable.mean())}

# A acting: re-read the learner (per-learner prior) only when flagged
for s in SCORES:
    R[f"flag_{s}"] = R[f"flag_{s}"].astype(bool)
new = R[R.split == "new_school"].copy()
new["gain"] = new.brier - new.brier_adapt
A = {"brier_no_action": float(new.brier.mean()), "brier_adapt_all": float(new.brier_adapt.mean())}
for s in SCORES:
    fl = new[f"flag_{s}"]
    A[f"gain_flagged_{s}"] = float(new[fl].gain.mean())
    A[f"gain_flagged_{s}_ci"] = boot(new[fl], lambda df: df.gain.mean())
    A[f"gain_unflagged_{s}"] = float(new[~fl].gain.mean())
    A[f"brier_gate_{s}"] = float(np.where(fl, new.brier_adapt, new.brier).mean())
    A[f"n_flagged_{s}"] = int(fl.sum())
rand = [new.sample(frac=FLAG, random_state=i).gain.mean() for i in range(200)]
A["gain_random"] = float(np.mean(rand)); A["gain_random_ci"] = [float(np.percentile(rand, 2.5)), float(np.percentile(rand, 97.5))]
A["gain_all"] = float(new.gain.mean())
A["share_helped_all"] = float((new.gain > 0).mean())
out["A"] = A

# distributions for the dashboard (new-school sequences)
def hist(col, lo, hi, bins=24):
    edges = np.linspace(lo, hi, bins + 1)
    res = {"edges": edges.round(4).tolist()}
    for lab, g in (("reliable", new[~new.unreliable]), ("unreliable", new[new.unreliable])):
        h, _ = np.histogram(g[col].clip(lo, hi), edges)
        res[lab] = (h / len(g)).round(5).tolist()
    return res
dist = {"confidence": hist("confidence", 0, 1), "evidence": hist("evidence", -1.6, 0)}

# decile calibration of each score vs future error
dec = {}
for s in SCORES:
    q = pd.qcut(new[s].rank(method="first"), 10, labels=False)
    dec[s] = new.groupby(q).agg(brier=("brier", "mean"), unreliable=("unreliable", "mean"),
                                gain=("gain", "mean")).round(4).to_dict("list")

# example learners: real sequences from the unseen schools
def pick(mask, n, by, asc):
    return new[mask].sort_values(by, ascending=asc).head(n)
ex = pd.concat([
    pick(new.flag_evidence & ~new.flag_confidence & (new.gain > 0.05) & (new.n >= 12), 3, "gain", False).assign(kind="evidence caught it, confidence did not"),
    pick(new.flag_evidence & new.flag_confidence & (new.n >= 12), 2, "gain", False).assign(kind="both flagged"),
    pick(~new.flag_evidence & ~new.unreliable & (new.n >= 12), 2, "confidence", False).assign(kind="not flagged, tutor read the learner well"),
    pick(~new.flag_evidence & new.unreliable & (new.n >= 12), 2, "brier", False).assign(kind="missed: unreliable but not flagged"),
])
examples = [dict(id=f"L{i+1:02d}", kind=r.kind, skill=r.skill, school=int(r.heldout), x=r.x, p=r.p, pa=r.pa, L=r.L,
                 confidence=round(r.confidence, 3), evidence=round(r.evidence, 3), brier=round(r.brier, 3),
                 brier_adapt=round(r.brier_adapt, 3), L0_individual=round(r.L0_individual, 3),
                 flag_evidence=bool(r.flag_evidence), flag_confidence=bool(r.flag_confidence))
            for i, r in enumerate(ex.rename(columns=lambda c: c.lstrip('_')).itertuples())]

json.dump(out, open(ROOT / "results/summary.json", "w"), indent=2)
json.dump({"summary": out, "dist": dist, "deciles": dec, "examples": examples, "K": 5, "H": 10},
          open(ROOT / "docs/data.json", "w"))
print(json.dumps(out, indent=1)[:4000])
