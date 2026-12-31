"""Part 7 of PROTOCOL.md: does seeing a result change the next confidence rating? (Confidence Database, assigned feedback)

python src/feedback.py simulate
python src/feedback.py run <folder 'Confidence Database'>    -> results/feedback.json and .md
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT, B, LAGS, MIN = Path(__file__).resolve().parents[1], 5000, 5, 50


def person(t):
    """Slopes for one person's trials in order (cols: y result, c confidence 0-1, run = unbroken stretch of trials).

    past:   this rating on the previous result, given this result, the previous rating and time.
    future: placebo, this rating on the next result, given this result and time. No feedback can act here. (Adjusting for the next
            rating as well would bias it, since that rating depends on both.)
    past5:  sum of the slopes on the last five results.
    """
    y, c, run = (t[k].to_numpy(float) for k in ("y", "c", "run"))
    time, one = np.linspace(-.5, .5, len(t)), np.ones(len(t))
    def ols(X, v):
        k = np.isfinite(X).all(1) & np.isfinite(v)
        return np.linalg.lstsq(X[k], v[k], rcond=None)[0] if k.sum() >= MIN else np.full(X.shape[1], np.nan)
    def lag(v, n):
        o = np.full(len(v), np.nan)
        if n > 0: o[n:] = np.where(run[n:] == run[:-n], v[:-n], np.nan)
        else: o[:n] = np.where(run[:n] == run[-n:], v[-n:], np.nan)
        return o
    past = ols(np.column_stack([lag(y, 1), y, lag(c, 1), time, one]), c)[0]
    future = ols(np.column_stack([lag(y, -1), y, time, one]), c)[0]
    many = ols(np.column_stack([*(lag(y, n) for n in range(1, LAGS + 1)), y, lag(c, 1), time, one]), c)[:LAGS]
    return dict(past=past, future=future, past5=many.sum(), acc=np.nanmean(y), conf=np.nanmean(c))


def ci(x): return [float(x[0])] + [float(q) for q in np.nanpercentile(x[1:], [2.5, 97.5])]


def draws(n, rng): return np.vstack([np.arange(n), rng.integers(0, n, (B, n))])


def between(p):
    """Feedback minus no feedback, people resampled within group."""
    rng, a, b = np.random.default_rng(8), p[p.fb == 1], p[p.fb == 0]; ia, ib = draws(len(a), rng), draws(len(b), rng); out = dict(n_feedback=len(a), n_none=len(b))
    for k in ("past", "future", "past5", "past_minus_future"):
        va, vb = (np.nanmean((g.past - g.future if k == "past_minus_future" else g[k]).to_numpy()[i], 1) for g, i in ((a, ia), (b, ib)))
        out[k] = dict(feedback=ci(va), none=ci(vb), difference=ci(va - vb))
    return out


def within(p):
    q = p.assign(past_minus_future=p.past - p.future).pivot(index="s", columns="fb"); ix = draws(len(q), np.random.default_rng(8)); out = dict(n=len(q))
    for k in ("past", "future", "past5", "past_minus_future"):
        va, vb = (np.nanmean(q[k][g].to_numpy()[ix], 1) for g in (1, 0)); out[k] = dict(feedback=ci(va), none=ci(vb), difference=ci(va - vb))
    return out


def transfer(p, q):
    """Confidence in a second task without feedback, on accuracy in the first task given accuracy in the second; slope with minus without feedback."""
    d = p.set_index("s")[["fb", "acc"]].join(q.set_index("s")[["acc", "conf"]], rsuffix="2"); rng = np.random.default_rng(8); v = {}
    for g in (1, 0):
        x = d[d.fb == g]; X = np.column_stack([x.acc, x.acc2, np.ones(len(x))]); y = x.conf.to_numpy()
        v[g] = np.array([np.linalg.lstsq(X[i], y[i], rcond=None)[0][0] for i in draws(len(x), rng)])
    return dict(feedback=ci(v[1]), none=ci(v[0]), difference=ci(v[1] - v[0]))


def people(d): return pd.DataFrame([dict(s=s, fb=f, **person(t)) for (s, f), t in d.groupby(["s", "fb"], sort=False)])


def read(folder, name):
    d = pd.read_csv(Path(folder) / f"data_{name}.csv", skipinitialspace=True); top = dict(Kantner_2010=3).get(name, 4)
    num = lambda k: pd.to_numeric(d[k], errors="coerce")
    y, c = (num("Stimulus") == num("Response")).astype(float).where(num("Response").notna()), num("Confidence")
    c = ((c - 1) / (top - 1)).where(c.between(1, top))
    if name == "Siedlecka_2019": fb, run = d.Condition.str.strip().eq("feedback").astype(int), d.Block
    elif name == "Kantner_2010": fb, run = (~d.Condition.str.contains("no feedback")).astype(int), 0
    else: fb, run = d.Feedback, d.Task if "Task" in d else d.Day
    return pd.DataFrame(dict(s=d.Subj_idx, fb=fb, run=run, y=y, c=c))


def run(folder):
    out, keep = {}, lambda p: p[p.acc >= .55]
    h = read(folder, "Haddara_2022_Expt1"); p, q = people(h[h.run == 1]), people(h[h.run == 2])
    out["haddara1"] = between(p); out["haddara1_acc55"] = between(keep(p)); out["transfer"] = transfer(p, q)
    out["haddara1_task2"] = between(q.assign(fb=q.s.map(p.set_index("s").fb)))        # nobody sees results here
    out["haddara2"] = between(people(read(folder, "Haddara_2022_Expt2"))); out["kantner"] = between(people(read(folder, "Kantner_2010")))
    out["siedlecka"] = within(people(read(folder, "Siedlecka_2019")))
    lo = lambda x: x[1] > 0; zero = lambda x: x[1] <= 0 <= x[2]
    out["supported"] = dict(R1=lo(out["haddara1"]["past"]["difference"]), R2=zero(out["haddara1"]["future"]["difference"]) and lo(out["haddara1"]["past_minus_future"]["difference"]),
                            R3={k: lo(out[k]["past"]["difference"]) for k in ("haddara2", "kantner", "siedlecka")}, R4=lo(out["haddara1"]["past5"]["difference"]), R5=lo(out["transfer"]["difference"]))
    (ROOT / "results/feedback.json").write_text(json.dumps(out, indent=1)); s = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    L = ["| Study | People (feedback / none) | Slope | Feedback | No feedback | Difference |", "|---" * 6 + "|"]
    for k, v in out.items():
        if k in ("transfer", "supported"): continue
        L += [f"| {k} | {v.get('n_feedback', v.get('n'))} / {v.get('n_none', 'same')} | {m} | " + " | ".join(s(v[m][g]) for g in ("feedback", "none", "difference")) + " |" for m in ("past", "future", "past_minus_future", "past5")]
    L += ["| transfer to task 2 | | accuracy in task 1 | " + " | ".join(s(out["transfer"][g]) for g in ("feedback", "none", "difference")) + " |", "", f"Supported: {out['supported']}"]
    (ROOT / "results/feedback.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


def simulate():
    """People with a drifting state, noisy self-monitoring and sticky ratings. Feedback sharpens calibration in every case; it moves the next rating by `eff`."""
    rng = np.random.default_rng(1)
    for eff in (0, .01, .02):
        hit, est = [], []
        for _ in range(12):
            rows = []
            for s in range(443):
                n, f = 330, int(s < 225); e = rng.normal(size=n); st = np.zeros(n)
                for i in range(1, n): st[i] = .97 * st[i - 1] + .24 * e[i]
                base, sens, stick = rng.normal(.55, .2), rng.gamma(2, .06) * (1 + .4 * f), rng.uniform(0, .4)
                y = (rng.random(n) < 1 / (1 + np.exp(-(rng.normal(1, .4) + .3 * st)))).astype(float); c, was = np.zeros(n), base
                for i in range(n):
                    z = base + sens * (y[i] - .7) + .05 * st[i] + stick * (was - base) + (eff * f * (y[i - 1] - .7) if i else 0) + rng.normal(0, .2); was = c[i] = np.clip(np.round(z * 3) / 3, 0, 1)
                rows.append(pd.DataFrame(dict(s=s, fb=f, run=0, y=y, c=c)))
            p = people(pd.concat(rows)); a, b = p[p.fb == 1], p[p.fb == 0]; g = lambda k: (a[k].mean() - b[k].mean(), (a[k].var() / len(a) + b[k].var() / len(b)) ** .5)
            (d, se), (d2, se2) = g("past"), g("future"); est.append([d, se, d2, se2]); hit.append([d > 1.96 * se, abs(d2) > 1.96 * se2])
        print("effect", eff, "past diff, se, future diff, se", np.mean(est, 0).round(4), "detected past / future", np.mean(hit, 0).round(2))


if __name__ == "__main__": simulate() if sys.argv[1] == "simulate" else run(sys.argv[2])
