"""Does the tutor know when it is out of its depth?

Leave-one-school-out study on ASSISTments 2009-2010 (skill builder).
For every held-out school we fit per-skill BKT on the other schools, then for
each learner-skill sequence we look at the first K answers (the 'prefix') and ask:

  D1  Detection   Does a competence score computed on the prefix flag the
                  sequences whose *future* predictions will be poor?
  D2  Shift       Does the score tell learners from the unseen school apart
                  from unseen learners of the training schools?
  G   Gating      A threshold set on in-distribution learners (20% flag rate):
                  what flag rate does it actually give in the new school?
  A   Acting      When the gate fires the tutor 're-reads' the learner
                  (per-learner prior fitted on the prefix). Does acting on
                  flagged learners help more than acting on random ones?

Two competence scores are compared:
  confidence  the model's own predictive certainty for the next answer, |p-0.5|*2
  evidence    mean log-likelihood the model assigned to the prefix answers
              (how well the model has been explaining this learner so far)
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent))
import bkt

ROOT = Path(__file__).resolve().parents[1]
K, H = 5, 10            # prefix length, future horizon
N_SKILLS, N_SCHOOLS = 30, 8
FLAG_RATE = 0.20
rng = np.random.default_rng(0)

d = pd.read_csv(ROOT / "data/raw/as.csv", low_memory=False, encoding="latin1")
d = d[(d.original == 1)].dropna(subset=["skill_name"]).sort_values("order_id")
d = d.drop_duplicates(["order_id", "skill_name"])
seq = (d.groupby(["user_id", "skill_name"])
         .agg(school=("school_id", "first"), x=("correct", lambda s: list(s.astype(int))))
         .reset_index())
seq["n"] = seq.x.str.len()
skills = (seq[seq.n >= K + 3].skill_name.value_counts().head(N_SKILLS).index.tolist())
seq = seq[seq.skill_name.isin(skills)]
user_school = d.groupby("user_id").school_id.agg(lambda s: s.mode().iloc[0])
seq["school"] = seq.user_id.map(user_school)
schools = (d[d.skill_name.isin(skills)].groupby("school_id").user_id.nunique()
             .sort_values(ascending=False).head(N_SCHOOLS).index.tolist())
print(f"{len(seq)} sequences, {seq.user_id.nunique()} learners, {len(skills)} skills, held-out schools {schools}")


def evaluate(params, rows):
    """Score each learner-skill sequence (len >= K+3) of one skill."""
    rows = rows[rows.n >= K + 3]
    if len(rows) == 0:
        return []
    X, M = bkt.pad(rows.x.tolist())
    P, Lp = bkt.forward(params, X, M)
    Mpre = M.copy(); Mpre[:, K:] = False
    L0i = bkt.refit_prior(params, X, Mpre)
    Pa, _ = bkt.forward(params, X, M, L0=L0i)
    out = []
    for i, r in enumerate(rows.itertuples()):
        hi = min(r.n, K + H)
        pre_p = np.clip(P[i, :K], 1e-6, 1 - 1e-6); pre_x = X[i, :K]
        ev = np.mean(pre_x * np.log(pre_p) + (1 - pre_x) * np.log(1 - pre_p))
        fx, fp, fa = X[i, K:hi], P[i, K:hi], Pa[i, K:hi]
        out.append(dict(user=int(r.user_id), skill=r.skill_name, school=int(r.school), n=int(r.n),
                        confidence=float(abs(P[i, K] - 0.5) * 2), evidence=float(ev),
                        brier=float(np.mean((fp - fx) ** 2)), brier_adapt=float(np.mean((fa - fx) ** 2)),
                        L0_individual=float(L0i[i]),
                        _x=X[i, :hi].astype(int).tolist(), _p=P[i, :hi].round(4).tolist(),
                        _pa=Pa[i, :hi].round(4).tolist(), _L=Lp[i, :hi].round(4).tolist()))
    return out


records, params_log = [], {}
for fold, sch in enumerate(schools):
    train_users = seq[seq.school != sch].user_id.unique()
    id_users = set(rng.choice(train_users, size=int(0.15 * len(train_users)), replace=False))
    for sk in skills:
        s = seq[seq.skill_name == sk]
        tr = s[(s.school != sch) & (~s.user_id.isin(id_users))]
        if len(tr) < 30:
            continue
        p = bkt.fit(tr.x.tolist())
        params_log[f"{sch}|{sk}"] = [round(float(v), 4) for v in p]
        for split, rows in (("in_dist", s[s.user_id.isin(id_users)]), ("new_school", s[s.school == sch])):
            for rec in evaluate(p, rows):
                rec.update(fold=fold, heldout=int(sch), split=split)
                records.append(rec)
    print(f"fold {fold} school {sch} done, {len(records)} records", flush=True)

R = pd.DataFrame(records)
R.drop(columns=[c for c in R.columns if c.startswith("_")]).to_csv(ROOT / "results/sequences.csv", index=False)
R.to_pickle(ROOT / "results/sequences_full.pkl")
json.dump(params_log, open(ROOT / "results/bkt_params.json", "w"))
print("saved", len(R))
