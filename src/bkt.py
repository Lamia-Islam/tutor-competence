"""Minimal, vectorised Bayesian Knowledge Tracing (BKT).

Parameters per skill: prior P(L0), learn P(T), guess P(G), slip P(S).
Sequences are padded to a matrix with mask; the forward filter runs across all
sequences of a skill at once.
"""
import numpy as np
from scipy.optimize import minimize

EPS = 1e-6
BOUNDS = [(0.01, 0.99), (0.01, 0.5), (0.01, 0.4), (0.01, 0.4)]  # L0, T, G, S


def pad(seqs):
    n = max(len(s) for s in seqs)
    X = np.zeros((len(seqs), n))
    M = np.zeros((len(seqs), n), dtype=bool)
    for i, s in enumerate(seqs):
        X[i, : len(s)] = s
        M[i, : len(s)] = True
    return X, M


def forward(params, X, M, L0=None):
    """Return predicted P(correct) at each step (before seeing it) and P(L) after each step.

    L0 may be an array (one prior per sequence) to individualise the prior.
    """
    l0, t, g, s = params
    L = np.full(X.shape[0], l0) if L0 is None else np.asarray(L0, float).copy()
    P = np.zeros_like(X)
    Lpost = np.zeros_like(X)
    for j in range(X.shape[1]):
        p = L * (1 - s) + (1 - L) * g
        P[:, j] = p
        x = X[:, j]
        post_c = L * (1 - s) / np.clip(p, EPS, None)
        post_w = L * s / np.clip(1 - p, EPS, None)
        post = np.where(x == 1, post_c, post_w)
        newL = post + (1 - post) * t
        L = np.where(M[:, j], newL, L)
        Lpost[:, j] = L
    return P, Lpost


def loglik(params, X, M, L0=None):
    P, _ = forward(params, X, M, L0)
    P = np.clip(P, EPS, 1 - EPS)
    ll = X * np.log(P) + (1 - X) * np.log(1 - P)
    return (ll * M).sum()


def fit(seqs, starts=((0.3, 0.1, 0.2, 0.1), (0.6, 0.2, 0.15, 0.08), (0.2, 0.05, 0.3, 0.15))):
    X, M = pad(seqs)
    best = None
    for x0 in starts:
        r = minimize(lambda p: -loglik(p, X, M), x0, method="L-BFGS-B", bounds=BOUNDS)
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def refit_prior(params, X, M, grid=np.linspace(0.02, 0.98, 49)):
    """Per-sequence maximum-likelihood prior P(L0), other parameters fixed.

    This is the 're-read the learner' action: estimate where *this* learner
    started from their own answers instead of the population prior.
    """
    best_ll = np.full(X.shape[0], -np.inf)
    best_l0 = np.full(X.shape[0], params[0])
    for l0 in grid:
        P, _ = forward(params, X, M, L0=np.full(X.shape[0], l0))
        P = np.clip(P, 1e-6, 1 - 1e-6)
        ll = ((X * np.log(P) + (1 - X) * np.log(1 - P)) * M).sum(1)
        upd = ll > best_ll
        best_ll[upd] = ll[upd]
        best_l0[upd] = l0
    return best_l0
