"""Split confidence ratings into evidence, stable personal level, slower and faster personal changes, and a remainder.

Ratings are first cleaned of what can be observed about the answer (correctness, difficulty, condition, item).
If two ratings by one person still share a source, what is left of them covaries. The covariance far apart is the
stable level; the extra covariance at shorter distances is what changes with time.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class Scale:
    """Distances at which ratings are compared.

    edges:   lower limits of the bins of time (or trials) between two ratings; the last bin is open.
    anchors: bins that define the parts, nearest first.
    parts:   one name per anchor. Each part is the covariance at its anchor minus that at the next; the last is the stable level.
    """
    edges: tuple
    anchors: tuple
    parts: tuple
    labels: tuple

    def __post_init__(self):
        if len(self.anchors) != len(self.parts) or len(self.labels) != len(self.edges):
            raise ValueError("need one part per anchor and one label per edge")
        if list(self.edges) != sorted(set(self.edges)) or list(self.anchors) != sorted(set(self.anchors)):
            raise ValueError("edges and anchors must increase")


TRIALS = Scale((1, 2, 5, 10, 25, 50, 100), (0, 3, 6), ("carry_over", "drift", "stable"),
               ("1", "2-4", "5-9", "10-24", "25-49", "50-99", "100+"))
"""Distance in trials."""
DAYS = Scale((0, 5 / 1440, 60 / 1440, 1, 7, 30, 90), (0, 1, 3, 6), ("carry_over", "session", "drift", "stable"),
             ("<5 min", "5-60 min", "1-24 h", "1-7 d", "7-30 d", "30-90 d", "90+ d"))
"""Distance in days, for learning platforms and diaries."""


@dataclass
class Result:
    shares: pd.DataFrame          # % of rating variance: estimate, se, low, high
    curve: pd.DataFrame           # covariance by distance
    n_people: int
    n_ratings: int
    total_variance: float
    scale: Scale
    warnings: list = field(default_factory=list)

    def reliability(self, n):
        """Expected correlation between a person's mean of n consecutive ratings and another such mean, far away in time.

        Only for distances in trials, because it needs the spacing of the ratings. Assumes that questions are mixed at random and
        that the stable level no longer changes beyond the farthest distance, so it is an upper guide, not a guarantee.
        """
        if self.scale.edges[0] != 1: raise ValueError("reliability needs distances in trials")
        c = self.curve.covariance.to_numpy(); s = c[self.scale.anchors[-1]]
        out = []
        for m in np.atleast_1d(n).astype(int):
            k = np.arange(1, m); b = np.searchsorted(self.scale.edges, k, side="right") - 1
            out.append(s / ((self.total_variance + 2 / m * ((m - k) * c[b]).sum()) / m))
        return np.clip(out, 0, 1) if np.ndim(n) else float(np.clip(out[0], 0, 1))

    def __str__(self):
        t = self.shares.round(1).to_string()
        return f"{self.n_people} people, {self.n_ratings} ratings. % of rating variance:\n{t}" + "".join(f"\nnote: {w}" for w in self.warnings)


def _design(d, evidence):
    """Intercept plus evidence columns: numbers as they are, everything else as categories."""
    X = [np.ones(len(d))]
    for c in evidence:
        v = d[c]
        if pd.api.types.is_bool_dtype(v) or pd.api.types.is_numeric_dtype(v): X.append(v.to_numpy(float) - v.mean())
        else: X += list(pd.get_dummies(v, drop_first=True).to_numpy(float).T)
    return np.column_stack(X)


def _pairs(t, e, edges, ctx, run):
    """One person, sorted by time: sum of products and number of pairs per bin. With ctx: only pairs in different contexts."""
    def sums(t, e):
        cs = np.r_[0, np.cumsum(e)]; n = len(t)
        # for each rating, how many later-or-equal positions start before each edge
        hi = np.searchsorted(t, t[:, None] + np.r_[edges, np.inf][None, :], side="left")
        hi = np.maximum(hi, np.arange(n)[:, None] + 1); hi[:, -1] = n
        return (e[:, None] * (cs[hi[:, 1:]] - cs[hi[:, :-1]])).sum(0), (hi[:, 1:] - hi[:, :-1]).sum(0)
    def grouped(g):
        S, N = np.zeros(len(edges)), np.zeros(len(edges))
        for i in pd.Series(np.arange(len(t))).groupby(g, sort=False).indices.values():
            if len(i) > 1: a, b = sums(t[i], e[i]); S += a; N += b
        return S, N
    S, N = sums(t, e) if run is None else grouped(run)
    if ctx is not None:
        a, b = grouped(ctx if run is None else pd.factorize(pd.MultiIndex.from_arrays([ctx, run]))[0]); S, N = S - a, N - b
    return S, N


def decompose(data, person, confidence, time, evidence=(), item=None, context=None, run=None, cluster=None,
              scale=TRIALS, min_pairs=5, level=.95, residual=None):
    """Split confidence ratings into their sources.

    data:       one row per rating.
    person, confidence, time: column names. time is a trial number or a time in the unit of scale.edges.
    evidence:   columns observed about this answer (correct, difficulty, condition...). Numbers enter linearly, text as categories.
    item:       column with the question or stimulus; its usual rating by other people is removed, shrunk for rare items.
    context:    compare only ratings in different contexts (topic, task), so that shared content cannot explain similarity.
    run:        compare only ratings within the same run (block, session).
    cluster:    people in the same cluster (class, lab) are not independent; uncertainty is computed over clusters.
    residual:   column with ratings already cleaned by you; evidence and item are then not used for cleaning.

    Every person counts equally, and the same people contribute at every distance that defines a part.
    """
    cols = [c for c in dict.fromkeys([person, confidence, time, *evidence, item, context, run, cluster, residual]) if c is not None]
    missing = [c for c in cols if c not in data]
    if missing: raise KeyError(f"columns not in data: {missing}")
    d = data[cols].dropna(); notes = []
    if len(d) < len(data): notes.append(f"{len(data) - len(d)} rows with missing values dropped")
    d = d.sort_values([person, time], kind="stable"); y = d[confidence].to_numpy(float)
    if not len(d) or np.ptp(y) == 0: raise ValueError("confidence does not vary")
    if residual is not None: e = d[residual].to_numpy(float)
    else:
        X = _design(d, evidence); e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        if item is not None:
            r = pd.Series(e, d.index); g, o = r.groupby(d[item]), r.groupby([d[person], d[item]])
            e = e - ((g.transform("sum") - o.transform("sum")) / (g.transform("size") - o.transform("size") + 10)).to_numpy()
    ids, p = np.unique(d[person].to_numpy(), return_inverse=True); cut = np.r_[0, np.flatnonzero(np.diff(p)) + 1, len(p)]
    t = d[time].to_numpy(float); cx = None if context is None else pd.factorize(d[context])[0]; rn = None if run is None else pd.factorize(d[run])[0]
    K = len(scale.edges); S, N = np.zeros((len(ids), K)), np.zeros((len(ids), K))
    for i, (a, b) in enumerate(zip(cut[:-1], cut[1:])):
        S[i], N[i] = _pairs(t[a:b], e[a:b], scale.edges, None if cx is None else cx[a:b], None if rn is None else rn[a:b])
    keep = (N[:, list(scale.anchors)] >= min_pairs).all(1)
    if keep.sum() < 3: raise ValueError(f"only {keep.sum()} people have at least {min_pairs} pairs of ratings at every distance needed")
    if (~keep).any(): notes.append(f"{(~keep).sum()} people without enough ratings at every distance left out")
    size = np.diff(cut); avg = lambda v: np.add.reduceat(v, cut[:-1]) / size
    ok = N >= min_pairs; C = np.divide(S, N, out=np.zeros_like(S), where=ok)
    # per person: products by distance, whether present, squared residual, mean residual, squared rating, mean rating
    D = np.column_stack([C, ok, avg(e * e), avg(e), avg(y * y), avg(y), avg(e) ** 2, avg(y) ** 2, np.ones(len(ids))])[keep]

    def stat(T):
        """All quantities from sums over people. Products between different people are subtracted, so few people do not bias it."""
        T = np.atleast_2d(T); n = T[:, -1]; c = T[:, :K] / np.where(T[:, K:2 * K] > 0, T[:, K:2 * K], np.nan)
        ee, em, yy, ym, em2, ym2 = (T[:, 2 * K + j] for j in range(6))
        xe, xy = (em ** 2 - em2) / (n * (n - 1)), (ym ** 2 - ym2) / (n * (n - 1))
        c = c - xe[:, None]; var, tot = ee / n - xe, yy / n - xy; a = [c[:, i] for i in scale.anchors]
        parts = [u - v for u, v in zip(a[:-1], a[1:])] + [a[-1]]
        return np.column_stack([c, var, tot, *(100 * q / tot for q in [tot - var, *parts[::-1], var - a[0]])])

    tot = D.sum(0); est = stat(tot)[0]
    if cluster is None: G = D
    else: G = pd.DataFrame(D).groupby(pd.factorize(d[cluster].to_numpy()[cut[:-1]][keep])[0]).sum().to_numpy()
    J = stat(tot - G); m = len(G); se = np.sqrt((m - 1) / m * ((J - J.mean(0)) ** 2).sum(0)); q = stats.t.ppf(.5 + level / 2, m - 1)
    tab = lambda s, index, name: pd.DataFrame({name: est[s], "se": se[s], "low": est[s] - q * se[s], "high": est[s] + q * se[s]}, index=index)
    if m < 20: notes.append(f"only {m} independent {'people' if cluster is None else 'clusters'}: intervals are rough")
    names = ["evidence", *scale.parts[::-1], "remainder"]
    return Result(tab(slice(K + 2, None), names, "share"), tab(slice(0, K), list(scale.labels), "covariance"), int(keep.sum()), int(size[keep].sum()),
                  float(est[K + 1]), scale, notes)
