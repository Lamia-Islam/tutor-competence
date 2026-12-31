"""Fit one tutor on one fold; save its predictions for real learners and for learners simulated from the tutor.

python src/tutors.py <as2009|as2017|eedi> <bkt|pfa|dkt> <fold> [seed]
"""
import pickle, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import bkt
from data import ROOT, K, H, load, folds

warnings.filterwarnings("ignore", category=FutureWarning)
W, N = 200, K + H


def table(d, users, shortest=K + 3):
    """Sequences of at least `shortest` answers by these learners, with positions of the first K+H rows in d."""
    g = d[d.user.isin(users)]
    pos = g.groupby(["user", "sk"]).indices
    keys = [(u, s) for (u, s), ix in pos.items() if len(ix) >= shortest]
    I, M = np.zeros((len(keys), N), int), np.zeros((len(keys), N), bool)
    for r, k in enumerate(keys):
        ix = g.index.to_numpy()[pos[k]][:N]
        I[r, :len(ix)], M[r, :len(ix)] = ix, True
    return pd.DataFrame(keys, columns=["user", "sk"]), I, M


def run_bkt(d, tr, meta, X, M, rng, sims):
    P, A = np.full(X.shape, .5), np.full(X.shape, .5)
    S = [(np.zeros_like(X), np.full(X.shape, .5)) for _ in range(sims)]
    for sk, g in tr.groupby("sk"):
        rows = np.flatnonzero(meta.sk == sk)
        if len(rows) == 0: continue
        l0, t, gu, s = pr = bkt.fit(g.groupby("user").correct.agg(list).tolist())
        x, m = X[rows], M[rows]
        pre = m.copy(); pre[:, K:] = False
        P[rows] = bkt.forward(pr, x, m)[0]
        A[rows] = bkt.forward(pr, x, m, L0=bkt.refit_prior(pr, x, pre))[0]
        for Y, Q in S:
            L, y = rng.random(len(rows)) < l0, np.zeros_like(x)
            for j in range(N):
                y[:, j] = rng.random(len(rows)) < np.where(L, 1 - s, gu)
                L = L | (rng.random(len(rows)) < t)
            Y[rows], Q[rows] = y * m, bkt.forward(pr, y * m, m)[0]
    return P, S, A


def run_pfa(d, tr, meta, X, M, rng, sims):
    from sklearn.linear_model import LogisticRegression
    P = np.full(X.shape, .5)
    S = [(np.zeros_like(X), np.full(X.shape, .5)) for _ in range(sims)]
    feats = lambda s, f: np.column_stack([np.log1p(s), np.log1p(f)])
    for sk, g in tr.groupby("sk"):
        rows = np.flatnonzero(meta.sk == sk)
        if len(rows) == 0: continue
        by = g.groupby("user").correct
        s = by.cumsum() - g.correct
        m = LogisticRegression(C=10, max_iter=2000).fit(feats(s, by.cumcount() - s), g.correct)

        def play(x=None):
            y, p, s = np.zeros((len(rows), N)), np.zeros((len(rows), N)), np.zeros(len(rows))
            for j in range(N):
                p[:, j] = m.predict_proba(feats(s, j - s))[:, 1]
                y[:, j] = (rng.random(len(rows)) < p[:, j]) if x is None else x[:, j]
                s = s + y[:, j]
            return y, p
        P[rows] = play(X[rows])[1]
        for Y, Q in S:
            y, q = play()
            Y[rows], Q[rows] = y * M[rows], q
    return P, S, None


def run_dkt(d, tr, ev, I, M, seed, simulate=True):
    import torch, torch.nn as nn
    torch.set_num_threads(1); torch.manual_seed(seed)
    rng, n_sk = np.random.default_rng(10 + seed), int(d.sk.max()) + 1

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.emb, s.rnn = nn.Embedding(2 * n_sk + 1, 64), nn.LSTM(64, 100, batch_first=True)
            s.drop, s.out = nn.Dropout(.2), nn.Linear(100, n_sk)

        def forward(s, tok, first, sk):
            h = s.drop(s.rnn(s.emb(tok))[0])
            h = h.gather(1, first[..., None].expand(-1, -1, h.shape[-1]))   # state before the problem started
            return s.out(h).gather(2, sk[..., None])[..., 0]

    def arrays(g, width=None):
        """One row per learner (or per window): input token, first row of the problem, skill, answer, mask."""
        out = []
        for _, u in g.groupby("user"):
            sk, y, it = u.sk.to_numpy(), u.correct.to_numpy(), u.item.to_numpy()
            for a in range(0, len(u), width or len(u)):
                b = slice(a, a + (width or len(u)))
                s, c, i = sk[b], y[b], it[b]
                start = np.r_[True, i[1:] != i[:-1]]
                first = np.maximum.accumulate(np.where(start, np.arange(len(i)), 0))
                out.append((np.r_[2 * n_sk, (s + n_sk * c)[:-1]], first, s, c, u.index.to_numpy()[b]))
        T = max(len(o[0]) for o in out)
        arr = [np.stack([np.pad(o[k], (0, T - len(o[0]))) for o in out]) for k in range(5)]
        return arr, np.stack([np.arange(T) < len(o[0]) for o in out])

    users = tr.user.unique()
    val = set(rng.choice(users, int(.1 * len(users)), replace=False))
    packs = []
    for g in (tr[~tr.user.isin(val)], tr[tr.user.isin(val)]):
        a, m = arrays(g, W)
        packs.append([torch.tensor(v) for v in a[:3]] + [torch.tensor(a[3], dtype=torch.float32), torch.tensor(m)])
    net = Net(); opt = torch.optim.Adam(net.parameters(), 2e-3)
    bce = nn.functional.binary_cross_entropy_with_logits
    best, wait = (np.inf, None), 0
    for ep in range(30):
        net.train(); T, F, SK, Y, MM = packs[0]
        for b in np.array_split(rng.permutation(len(T)), max(1, len(T) // 32)):
            L = int(MM[b].sum(1).max())
            z = net(T[b, :L], F[b, :L], SK[b, :L])
            loss = bce(z[MM[b, :L]], Y[b, :L][MM[b, :L]])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); opt.step()
        net.eval()
        with torch.no_grad():
            T, F, SK, Y, MM = packs[1]; v = float(bce(net(T, F, SK)[MM], Y[MM]))
        if v < best[0] - 1e-5: best, wait = (v, {k: w.clone() for k, w in net.state_dict().items()}), 0
        else:
            wait += 1
            if wait == 3: break
    net.load_state_dict(best[1]); net.eval()

    # Real learners: whole history in order, no resets.
    p_real, p_sim, y_sim = (np.full(len(d), .5) for _ in range(3))
    a, m = arrays(ev)
    tok, first, sk, y, idx = a
    order = np.argsort(m.sum(1))
    with torch.no_grad():
        for b in np.array_split(order, max(1, len(order) // 64)):
            L = m[b].sum(1).max()
            p = torch.sigmoid(net(*(torch.tensor(v[b, :L]) for v in (tok, first, sk)))).numpy()
            p_real[idx[b, :L][m[b, :L]]] = p[m[b, :L]]
        # Simulated learners: same problems in the same order, answers drawn from the network's own predictions.
        for b in np.array_split(order, 8) if simulate else []:
            L = m[b].sum(1).max()
            t, st, h0, u = torch.full((len(b), 1), 2 * n_sk), None, None, None
            for j in range(L):
                h, st = net.rnn(net.emb(t), st)
                new = first[b, j] == j
                r = rng.random(len(b))
                h0 = h[:, 0].clone() if j == 0 else torch.where(torch.tensor(new)[:, None], h[:, 0], h0)
                u = r if j == 0 else np.where(new, r, u)       # rows of one problem share one draw
                q = torch.sigmoid(net.out(h0)).numpy()[np.arange(len(b)), sk[b, j]]
                yy = (u < q).astype(int)
                k = m[b, j]
                p_sim[idx[b, j][k]], y_sim[idx[b, j][k]] = q[k], yy[k]
                t = torch.tensor(sk[b, j] + n_sk * yy)[:, None]
    return np.where(M, p_real[I], .5), [(np.where(M, y_sim[I], 0.), np.where(M, p_sim[I], .5))], None, dict(val_loss=best[0], epochs=ep + 1)


if __name__ == "__main__":
    name, tutor, fold = sys.argv[1], sys.argv[2], int(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    t0 = time.time()
    d, skills, schools = load(name)
    f, sch, familiar = list(folds(d, schools))[fold]
    tr = d[(d.school != sch) & ~d.user.isin(familiar)]
    n_tr = tr.groupby("sk").user.nunique()
    new = set(d[d.school == sch].user)
    ev = d[d.user.isin(new | familiar)]
    meta, I, M = table(d, new | familiar)
    keep = meta.sk.map(n_tr).fillna(0).to_numpy() >= 30
    meta, I, M = meta[keep].reset_index(drop=True), I[keep], M[keep]
    X = np.where(M, d.correct.to_numpy()[I], 0).astype(float)
    meta["split"] = np.where(meta.user.isin(new), "new_school", "in_dist")
    meta["school"] = meta.user.map(d.groupby("user").school.first())
    if name == "eedi":
        meta["cls"] = meta.user.map(d.groupby("user").cls.first())
        t = d.minute.to_numpy()[I]
        meta["ordered"] = t[:, K] > t[:, K - 1]                       # answer 6 came in a later minute than answer 5
        r = np.where(M, d.rating.to_numpy()[I], np.nan)[:, :K]
        meta["n_rated"], meta["rating"] = np.isfinite(r).sum(1), np.nansum(r, 1) / np.maximum(np.isfinite(r).sum(1), 1) / 100
    meta["fold"], info = f, {}
    if tutor == "dkt": P, S, A, info = run_dkt(d, tr, ev, I, M, seed)
    else: P, S, A = dict(bkt=run_bkt, pfa=run_pfa)[tutor](d, tr, meta, X, M, np.random.default_rng([7, f]), 5)
    out = ROOT / "data/runs"; out.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(meta=meta, X=X, M=M, P=P, sims=S, adapt=A, info=info), open(out / f"{name}_{tutor}_{fold}_{seed}.pkl", "wb"))
    br = (((X - P) ** 2 * M)[:, K:].sum(1) / M[:, K:].sum(1))[meta.split == "new_school"].mean()
    print(f"{name} {tutor} fold {fold} seed {seed}: n={len(meta)} new-school Brier {br:.4f} {info} {time.time() - t0:.0f}s", flush=True)
