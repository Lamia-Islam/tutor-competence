"""Checks added after the confirmation run (exploratory).   python study/robust.py <unzipped database folder>     -> study/robust.json"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from run import HERE, evidence, pool
from confparts import decompose
from load import load, points


def placebo(a):
    """Same analysis with each person's ratings in random order: change over time must vanish."""
    folder, r = a; d = load(Path(folder) / "Confidence Database" / f"data_{r['name']}.csv", points(r["scale"])); d["trial"] = d.groupby("person").trial.transform(np.random.default_rng(1).permutation)
    s = decompose(d, "person", "y", "trial", evidence(d)).shares.share; return dict(name=r["name"], lab=r["lab"], drift=s.drift, carry_over=s.carry_over, stable=s.stable)


if __name__ == "__main__":
    c = pd.read_csv(HERE / "confirmation.csv"); t = pd.read_csv(HERE / "datasets.csv"); t = t[t.part == "confirmation"]; out = {}
    with Pool(4) as p: q = pd.DataFrame(p.map(placebo, [(sys.argv[1], r) for r in t.to_dict("records")], chunksize=2))
    out["shuffled"] = {k: pool(q, k) for k in ("drift", "carry_over", "stable")}
    f = lambda d: dict(person_minus_evidence=d.stable + d.drift - d.evidence, person_minus_own_evidence=d.own_stable + d.own_drift - d.own_evidence, carry_over_minus_drift=d.carry_over - d.drift)
    c = c.assign(**f(c)); K = ["person_minus_evidence", "person_minus_own_evidence", "stable", "drift", "carry_over", "carry_over_minus_drift", "gain"]
    g = c.set_index("name"); odd = ["Yeon_2019", "Desender_2018_Exp1", "Desender_2018_Exp2"]      # mixed or unusual scale coding
    for n, d in dict(all=c, without_odd_scales=c[~c.name.isin(odd)], at_least_30_people=c[c.people >= 30], short_scales=c[c.levels <= 6], long_scales=c[c.levels > 6]).items(): out[n] = {k: pool(d, k) for k in K}
    out["medians"] = c[["evidence", "stable", "drift", "carry_over", "remainder", "gain"]].median().to_dict()
    k = c.dropna(subset=["gain"]); z = k.gain / k.gain_se; out["subtracting"] = dict(helps_clearly=int((z > 2).sum()), hurts_clearly=int((z < -2).sum()), unclear=int((z.abs() <= 2).sum()))
    (HERE / "robust.json").write_text(json.dumps(out, indent=1))
    for n, v in out.items(): print(n, {a: ([round(b[x], 3) for x in ("mean", "low", "high")] + [b["datasets"]] if isinstance(b, dict) else round(b, 3)) for a, b in v.items()})
