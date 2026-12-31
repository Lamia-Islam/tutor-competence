"""Simulated ratings with known parts, to test the method or plan a study."""
import numpy as np
import pandas as pd


def simulate(people=50, trials=300, evidence=.15, stable=.25, drift=.08, carry_over=.07, drift_trials=60, carry_trials=2,
             ability=0., levels=None, seed=0):
    """Ratings whose variance has the given shares (the rest is noise).

    drift and carry_over are first-order autoregressive with the given time constants in trials.
    ability: correlation between a person's stable level and their skill. levels: round to this many rating steps.
    """
    noise = 1 - evidence - stable - drift - carry_over
    if noise < 0: raise ValueError("shares add up to more than 1")
    rng = np.random.default_rng(seed); z = rng.normal(size=people); skill = ability * z + np.sqrt(1 - ability ** 2) * rng.normal(size=people)
    def ar(tau):
        r = np.exp(-1 / tau); x = rng.normal(size=(people, trials))
        for t in range(1, trials): x[:, t] = r * x[:, t - 1] + np.sqrt(1 - r * r) * x[:, t]
        return x
    strength = rng.normal(size=(people, trials)); correct = rng.random((people, trials)) < 1 / (1 + np.exp(-(1 + strength + (skill[:, None] if ability else 0))))
    c = np.sqrt(evidence) * strength + np.sqrt(stable) * z[:, None] + np.sqrt(drift) * ar(drift_trials) + np.sqrt(carry_over) * ar(carry_trials) + np.sqrt(noise) * rng.normal(size=(people, trials))
    if levels: c = np.digitize(c, np.quantile(c, np.linspace(0, 1, levels + 1)[1:-1])) + 1
    i, t = np.indices(c.shape)
    return pd.DataFrame(dict(person=i.ravel(), trial=t.ravel() + 1, confidence=c.ravel(), correct=correct.ravel().astype(int), strength=strength.ravel()))
