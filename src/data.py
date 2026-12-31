"""Load ASSISTments 2009, 2017 or the Eedi sample as one ordered table of first answers on the 30 most practised skills."""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
K, H, N_SKILLS = 5, 10, 30
N_SCHOOLS = {"as2009": 8, "as2017": 4, "eedi": 5}   # for Eedi: blocks of whole classes


def load(name, full=False):
    if name == "as2009":
        d = pd.read_csv(ROOT / "data/raw/as.csv", low_memory=False, encoding="latin1",
                        usecols=["order_id", "user_id", "original", "correct", "skill_name", "school_id", "problem_id"])
        d = d[d.original == 1].dropna(subset=["skill_name"]).sort_values("order_id", kind="stable")
        d = d.drop_duplicates(["order_id", "skill_name"])
        d["school"] = d.user_id.map(d.groupby("user_id").school_id.agg(lambda s: s.mode().iloc[0]))
        d = d.rename(columns=dict(user_id="user", skill_name="skill", order_id="item", problem_id="question"))
        school_col = "school_id"
    elif name == "eedi":
        d = pd.read_csv(ROOT / "data/raw/eedi.csv").assign(item=lambda x: np.arange(len(x)))
        school_col = "school"
    else:
        d = pd.read_csv(ROOT / "data/raw/as2017.csv", low_memory=False,
                        usecols=["studentId", "skill", "correct", "original", "MiddleSchoolId", "startTime", "action_num", "problemId"])
        d = d[(d.original == 1) & (d.skill != "noskill")].sort_values(["startTime", "action_num"], kind="stable")
        d = d.rename(columns=dict(studentId="user", MiddleSchoolId="school", problemId="question")).assign(item=np.arange(len(d)))
        school_col = "school"
    d["correct"] = (d.correct > 0).astype(int)
    n = d.groupby(["user", "skill"]).size()
    skills = n[n >= K + 3].reset_index().skill.value_counts().head(N_SKILLS).index.tolist()
    everything = d.reset_index(drop=True)
    d = everything[everything.skill.isin(skills)]
    schools = d.groupby(school_col).user.nunique().sort_values(ascending=False).head(N_SCHOOLS[name]).index.tolist()
    keep = ["user", "skill", "school", "item", "correct"] + [c for c in ("cls", "minute", "rating") if c in d]
    d = d[keep].reset_index(drop=True)
    d["sk"] = d.skill.map({s: i for i, s in enumerate(skills)})
    if full: return d.assign(row=np.flatnonzero(everything.skill.isin(skills))), skills, schools, everything[["user", "skill", "item", "question", "correct"]]
    return d, skills, schools


def folds(d, schools):
    """Yield (fold, held-out school, familiar learners), with the same draw as Study 1."""
    users = d.groupby(["user", "skill"], sort=True).school.first().reset_index()
    rng = np.random.default_rng(0)
    for f, sch in enumerate(schools):
        tu = users[users.school != sch].user.unique()
        yield f, sch, set(rng.choice(tu, size=int(0.15 * len(tu)), replace=False))
