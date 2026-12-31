"""Exploratory checks on M5 (added after seeing it fail): timing of the two windows, and can the test see a real effect?

python src/confidence_check.py      -> results/confidence_check.json
"""
import json
import numpy as np, pandas as pd
from confidence import RUNS, WIN, slopes, summary
from data import ROOT

C = ["correct", "diff", "correct_diff", "before", "after"]
h = pd.read_pickle(RUNS / "conf_test.pkl"); h = h[h.before.notna()].reset_index(drop=True)
d = pd.read_csv(ROOT / "data/raw/eedi_rest.csv", usecols=["user", "skill", "minute"]); d = d[d.user.isin(h.user)]
unit = {0: 6e10, 1: 6e7}[int(d.minute.iloc[0] < 1e17)]                       # ns or us per minute, by pandas version
t = {u: (x.minute.to_numpy(), x.skill.to_numpy()) for u, x in d.groupby("user")}
back, ahead = np.empty(len(h)), np.empty(len(h))
for n, (u, s, m) in enumerate(zip(h.user, h.skill, h.minute)):
    T, S = t[u]; lo, hi = np.searchsorted(T, m, "left"), np.searchsorted(T, m, "right")
    back[n] = (m - T[lo - WIN: lo].mean()) / unit; ahead[n] = (T[hi:][S[hi:] != s][:WIN].mean() - m) / unit
h["back"], h["ahead"] = back / 60, ahead / 60                                 # mean distance of each window, hours


def m5(x, y="rating"):
    x = x[x.groupby("user").user.transform("size") >= 2]
    D = x[C + [y]] - x.groupby("user")[C + [y]].transform("mean")
    k = slopes(x.cls, D[C].to_numpy(), D[y].to_numpy())
    return dict(n=len(x), learners=int(x.user.nunique()), before=summary(k[:, 3]), after=summary(k[:, 4]), difference=summary(k[:, 3] - k[:, 4]))


ratio = np.log2((h.back + .05) / (h.ahead + .05))
out = dict(median_hours=dict(before=float(h.back.median()), after=float(h.ahead.median())), all=m5(h),
           balanced=m5(h[ratio.abs() < 1]), before_closer=m5(h[ratio <= -1]), after_closer=m5(h[ratio >= 1]),
           both_within_2h=m5(h[(h.back < 2) & (h.ahead < 2)]), before_within_2h=m5(h[h.back < 2]))
# planted effect: real ratings plus a known slope on the recent past
for b in (0.03, 0.05): out[f"planted_{b}"] = m5(h.assign(fake=h.rating + b * h.before), "fake")
(ROOT / "results/confidence_check.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, v if "n" not in v else (v["n"], v["learners"], *({q: [round(z, 3) for z in v[q]]} for q in ("before", "after", "difference"))))
sd = h.before - h.groupby("user").before.transform("mean"); print("within-learner sd of window", round(sd.std(), 3))
