"""Robustness check for action A: shrink the per-learner prior toward the population prior.
w = 1 is the full re-read used in the main analysis; w = 0 is no action."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); import bkt
ROOT = Path(__file__).resolve().parents[1]
R = pd.read_pickle(ROOT / "results/sequences_full.pkl"); P = json.load(open(ROOT / "results/bkt_params.json"))
R = R[R.split == "new_school"]
K = 5
res = {}
for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
    gains = []
    for (sch, sk), g in R.groupby(["heldout", "skill"]):
        p = P[f"{sch}|{sk}"]
        X, M = bkt.pad(g._x.tolist())
        L0 = (1 - w) * p[0] + w * g.L0_individual.values
        Pa, _ = bkt.forward(p, X, M, L0=L0)
        for i, (x, br) in enumerate(zip(g._x, g.brier)):
            gains.append(br - np.mean((Pa[i, K:len(x)] - np.array(x[K:])) ** 2))
    res[w] = float(np.mean(gains))
print(res); json.dump(res, open(ROOT / "results/shrinkage_check.json", "w"), indent=1)
