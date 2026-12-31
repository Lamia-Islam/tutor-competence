"""A correction that also knows how hard each question is and how the learner did in other topics.

Everything it uses is known after the learner's first K answers, apart from which question is asked next.
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from data import K
from replicate import logit

ITEM, SKILL, PRIOR = 10, 20, 3.0      # pseudo-answers for question and topic rates; prior weight for ability
sig = lambda z: 1 / (1 + np.exp(-z))


def rates(ev, train):
    """Smoothed first-answer success rate of every topic and question, from training learners only."""
    t = ev[ev.user.isin(train)]
    m = t.correct.mean()
    g = t.groupby("skill").correct.agg(["sum", "count"])
    skill = (g["sum"] + SKILL * m) / (g["count"] + SKILL)
    q = t.groupby(["skill", "question"]).correct.agg(["sum", "count"])
    base = skill.reindex(q.index.get_level_values(0)).to_numpy()
    return m, skill, (q["sum"] + ITEM * base) / (q["count"] + ITEM)


def per_row(ev, model):
    """For every answer: difficulty of the question against its topic, and the record in other topics before it."""
    m, skill, item = model
    s = ev.skill.map(skill).fillna(m).to_numpy()
    p = pd.Series(item.reindex(pd.MultiIndex.from_frame(ev[["skill", "question"]])).to_numpy()).fillna(pd.Series(s)).to_numpy()
    w = 1 / ev.groupby(["user", "item"]).correct.transform("size").to_numpy()      # one problem tagged with several skills counts once
    f = pd.DataFrame(dict(user=ev.user.to_numpy(), skill=ev.skill.to_numpy(), r=w * (ev.correct.to_numpy() - p), v=w * p * (1 - p)))
    before = f.groupby("user")[["r", "v"]].cumsum() - f.groupby(["user", "skill"])[["r", "v"]].cumsum()
    return pd.DataFrame(dict(diff=logit(p) - logit(s), ability=before.r / (before.v.clip(lower=0) + PRIOR)))


SETS = dict(old=["z", "early"], item=["z", "diff"], context=["z", "diff", "err", "ability"], no_tutor=["diff", "acc", "ability"])


def lines(X, P, M, rows, info):
    """One line per answer. rows: position of every answer in the full table."""
    i, j = np.nonzero(M)
    p = np.clip(P[:, :K], 1e-6, 1 - 1e-6); x = X[:, :K]
    early = (x - p).sum(1) / np.sqrt((p * (1 - p)).sum(1))
    return pd.DataFrame(dict(i=i, j=j, y=X[i, j], z=logit(P[i, j]), diff=info["diff"].to_numpy()[rows[i, j]], early=early[i], acc=x.mean(1)[i],
                             ability=info.ability.to_numpy()[rows[:, K - 1]][i], w=1 / M[:, K:].sum(1)[i]))


def add_error(T, m):
    """The learner's error on the first K answers after allowing for question difficulty (m: tutor + difficulty)."""
    q = m.predict_proba(T[["z", "diff"]])[:, 1]; pre = T.j < K
    g = pd.DataFrame(dict(i=T.i, r=(T.y - q) * pre, v=q * (1 - q) * pre)).groupby("i").sum()
    return T.assign(err=(g.r / (g.v + PRIOR)).reindex(T.i).to_numpy())


def fit(T):
    first = LogisticRegression(C=100).fit(T[["z", "diff"]], T.y)
    T = add_error(T, first); T = T[T.j >= K]
    return dict(first=first, **{n: LogisticRegression(C=100, max_iter=500).fit(T[c], T.y, sample_weight=T.w) for n, c in SETS.items()})


def apply(T, m):
    T = add_error(T, m["first"]); T = T[T.j >= K]
    return T.assign(raw=sig(T.z), **{n: m[n].predict_proba(T[c])[:, 1] for n, c in SETS.items()})
