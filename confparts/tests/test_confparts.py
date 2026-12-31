import numpy as np, pandas as pd, pytest
from confparts import DAYS, TRIALS, Scale, decompose, reading, simulate
from confparts.core import _pairs

ARGS = ("person", "confidence", "trial")


def test_pairs_match_brute_force():
    rng = np.random.default_rng(0); n = 60; t = np.sort(rng.integers(0, 40, n)).astype(float); e = rng.normal(size=n); c, r = rng.integers(0, 3, n), rng.integers(0, 2, n); edges = (0, 1, 5, 20)
    for ctx in (None, c):
        for run in (None, r):
            S, N = np.zeros(4), np.zeros(4)
            for i in range(n):
                for j in range(i + 1, n):
                    if (ctx is not None and c[i] == c[j]) or (run is not None and r[i] != r[j]): continue
                    b = np.searchsorted(edges, t[j] - t[i], side="right") - 1; S[b] += e[i] * e[j]; N[b] += 1
            s, k = _pairs(t, e, edges, ctx, run); assert np.allclose(s, S) and np.array_equal(k, N)


def test_shares_add_up_and_recover_truth():
    r = decompose(simulate(people=400, trials=300, seed=1), *ARGS, evidence=["strength"]); s = r.shares.share
    assert s.sum() == pytest.approx(100); assert s.evidence == pytest.approx(15, abs=1.5); assert s.stable == pytest.approx(25.6, abs=5); assert s.carry_over == pytest.approx(6.1, abs=1); assert s.drift == pytest.approx(5.4, abs=1.2)


def test_nothing_there():
    s = decompose(simulate(people=100, stable=0, drift=0, carry_over=0, seed=2), *ARGS, evidence=["strength"]).shares
    assert (s.loc[["stable", "drift", "carry_over"], "share"].abs() < 1.5).all()


def test_shuffling_time_removes_change_but_not_level():
    d = simulate(people=150, seed=3); rng = np.random.default_rng(0); d["trial"] = d.groupby("person").trial.transform(rng.permutation); s = decompose(d, *ARGS).shares.share
    assert abs(s.drift) < 1 and abs(s.carry_over) < 1 and s.stable > 15


def test_result_does_not_depend_on_units_or_row_order():
    d = simulate(people=40, seed=4); a = decompose(d, *ARGS).shares; b = decompose(d.assign(confidence=50 + 7 * d.confidence).sample(frac=1, random_state=0), *ARGS).shares
    assert np.allclose(a, b)


def test_reliability_forecast():
    a = simulate(people=3000, trials=400, drift=.05, carry_over=.1, drift_trials=15, seed=5); r = decompose(a[a.person < 600], *ARGS)
    m = lambda q: a[q].groupby("person").confidence.mean(); assert r.reliability(25) == pytest.approx(m(a.trial <= 25).corr(m(a.trial > 375)), abs=.05)


def test_context_ignores_topic_similarity():
    rng = np.random.default_rng(6); d = simulate(people=80, stable=.2, drift=0, carry_over=0, seed=6); d["topic"] = d.trial // 10 % 6; own = rng.normal(size=(80, 6)); d["confidence"] += own[d.person, d.topic]
    a, b = decompose(d, *ARGS, context="topic").shares.loc["carry_over"], decompose(d, *ARGS).shares.loc["carry_over"]
    assert a.low < 0 < a.high and b.low > 10


def test_days_scale_and_messages():
    d = simulate(people=30, trials=200, seed=7); d["day"] = d.trial * 1.0; d.loc[0, "confidence"] = np.nan
    with pytest.raises(ValueError, match="people have at least"): decompose(d, "person", "confidence", "day", scale=DAYS)
    with pytest.raises(KeyError): decompose(d, "person", "confidence", "nope")
    r = decompose(d, *ARGS); assert "missing" in " ".join(r.warnings); assert "stable" in str(r)
    with pytest.raises(ValueError): Scale((1, 2), (0,), ("a", "b"), ("x", "y"))


def test_reading_depends_on_ability():
    same = reading(simulate(people=200, evidence=.4, seed=8), "person", "confidence", "correct"); able = reading(simulate(people=200, evidence=.1, ability=.95, seed=8), "person", "confidence", "correct")
    assert same.auroc["gain"] > .01 > -.01 > able.auroc["gain"]
