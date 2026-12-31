"""Does a rating say more about the answer once the person's usual rating is subtracted?"""
import numpy as np
import pandas as pd
from scipy import stats


def _auc(s, y, w):
    o = np.unique(np.round(s, 9), return_inverse=True)[1]; a, b = np.bincount(o, w * y), np.bincount(o, w * (1 - y))
    return ((np.cumsum(b) - b / 2) * a).sum() / (a.sum() * b.sum())


def reading(data, person, confidence, correct, level=.95):
    """Area under the ROC curve for correct answers, over all people together: raw rating, and rating minus the person's mean of
    their other ratings. Every person counts equally. Jackknife over people. gain > 0 means that subtracting helps.
    """
    d = data[[person, confidence, correct]].dropna(); g = d.groupby(person)[confidence]; n = g.transform("size"); d = d[n > 1]; n = n[n > 1]
    y, c = d[correct].to_numpy(float), d[confidence].to_numpy(float); own = ((g.transform("sum")[d.index] - c) / (n - 1)).to_numpy()
    if not 0 < y.mean() < 1: raise ValueError("answers are all right or all wrong")
    p = pd.factorize(d[person])[0]; w = 1 / n.to_numpy(); m = p.max() + 1
    f = lambda w: np.array([_auc(c, y, w), _auc(c - own, y, w)]); e = f(w); J = np.array([f(np.where(p == i, 0, w)) for i in range(m)])
    e, J = np.r_[e, e[1] - e[0]], np.column_stack([J, J[:, 1] - J[:, 0]]); se = np.sqrt((m - 1) / m * ((J - J.mean(0)) ** 2).sum(0)); q = stats.t.ppf(.5 + level / 2, m - 1)
    return pd.DataFrame(dict(auroc=e, se=se, low=e - q * se, high=e + q * se), index=["raw", "relative", "gain"])
