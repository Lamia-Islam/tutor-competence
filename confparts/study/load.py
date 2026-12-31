"""Bring the Confidence Database (Rahnev et al. 2020, osf.io/s46pr) into one format, by rules that do not look at any result.

python study/load.py <unzipped database folder>     -> study/datasets.csv (eligibility and reason for every dataset)
"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent
MIN_PEOPLE, MIN_TRIALS = 10, 150
NOT_EVIDENCE = r"subj|conf|rt|resp|time|trial|block|session|day|date|run|order|age$|gender|sex|hand|accura|correct|error|aware|visib|pas|ease|rating|score|bonus|point|wager|reset|training|scale|idx|_id|count|number|name|initial|seed|key|mouse|pupil|eeg|liking|estimate|choice|decision|answer|report|feedback|country|education|iq|language|click|flip|reward|recall|item|list|incentive|emg|feeback|type3|solution|^exp$"
BETWEEN = r"condition|group|feedback|manipul"
OTHER_TYPES = r"visibility$|^PAS|difficulty|wedge|direction of error|many types"


def info(folder):
    d = pd.read_excel(Path(folder) / "Database_Information.xlsx"); d["name"] = d.Name_in_database.astype(str).str.strip().str.replace(r"^data_", "", regex=True)
    return d.drop_duplicates("name").set_index("name")


def lab(name): return name.lower().split("_")[0]


def load(path, points=None):
    """One dataset: person, trial, y (confidence), correct, evidence columns ev_*, session (if recorded). Raises ValueError with the reason if unusable.
    points: number of steps of the rating scale; if more values occur, only the most frequent ones are ratings (others are codes such as 0 or 999)."""
    r = pd.read_csv(path, low_memory=False, encoding_errors="replace"); r.columns = [str(c).strip() for c in r.columns]; low = {c.lower(): c for c in r.columns}
    who, conf = next((low[k] for k in ("subj_idx", "subject_id") if k in low), None), low.get("confidence")
    if who is None or conf is None: raise ValueError("no single confidence column")
    num = lambda c: pd.to_numeric(r[c], errors="coerce")
    d = pd.DataFrame(dict(person=r[who].astype(str), y=num(conf)))
    if points and d.y.nunique() > points: d["y"] = d.y.where(d.y.isin(d.y.value_counts().index[:points]))
    if "accuracy" in low: a = num(low["accuracy"])
    elif "correct" in low: a = num(low["correct"])
    elif {"stimulus", "response"} <= set(low):
        s, q = r[low["stimulus"]], r[low["response"]]; ok = s.notna() & q.notna(); S, R = set(s[ok].unique()), set(q[ok].unique())
        a = (s == q).astype(float).where(ok) if len(S) <= 10 and R <= S | {np.nan} else pd.Series(np.nan, r.index)
    else: a = pd.Series(np.nan, r.index)
    d["correct"] = a.where(a.isin([0, 1]))
    if "accuracy" not in low and "correct" not in low and d.correct.mean() < .5: d["correct"] = np.nan       # stimulus and response use different codes
    if d.correct.notna().mean() < .5 or d.correct.nunique() < 2: d["correct"] = np.nan
    trained = low.get("training")
    if trained is not None: d["y"] = d.y.where(~(num(trained) == 1))
    for c in r.columns:
        between = re.search(BETWEEN, c, re.I)
        if c in (who, conf) or (re.search(NOT_EVIDENCE, c, re.I) and not between): continue
        v = r[c]; varies = v.groupby(d.person).nunique().gt(1).mean() > .5
        if v.notna().mean() < .95 or v.nunique() < 2 or not (varies or between): continue
        if v.nunique() <= 12: d["ev_" + c] = v.astype(str)
        elif pd.api.types.is_numeric_dtype(v): d["ev_" + c] = v; d["ev_abs_" + c] = (v - v.median()).abs()
    s = next((low[k] for k in ("day", "session", "date") if k in low), None)
    if s is not None and r[s].groupby(d.person).nunique().median() > 1: d["session"] = r[s].astype(str)
    d["trial"] = d.groupby("person").cumcount() + 1
    d = d.dropna(subset=["y"]); d = d[d.groupby("person").y.transform("size") >= MIN_TRIALS]
    if d.person.nunique() < MIN_PEOPLE: raise ValueError(f"fewer than {MIN_PEOPLE} people with {MIN_TRIALS} ratings")
    if d.y.min() < 0: raise ValueError("signed or coded confidence")
    return d.reset_index(drop=True)


def points(scale):
    m = re.fullmatch(r"(\d+)[- ]point( scale)?", str(scale).strip()); return int(m.group(1)) if m else None


def table(folder):
    rows, meta = [], info(folder)
    for f in sorted((Path(folder) / "Confidence Database").glob("*.csv")):
        n = f.stem.replace("data_", "", 1); m = meta.loc[n] if n in meta.index else None; row = dict(name=n, lab=lab(n), listed=m is not None)
        if m is not None: row |= dict(domain=str(m.Category).strip(), type=" ".join(str(m.Confidence_type).split()), scale=str(m.Confidence_scale))
        try:
            if re.search(OTHER_TYPES, row.get("type", ""), re.I): raise ValueError("not a confidence rating")
            if re.search("left", row.get("scale", "")): raise ValueError("signed or coded confidence")
            d = load(f, points(row.get("scale"))); g = d.groupby("person").size()
            row |= dict(use=True, people=len(g), median_ratings=int(g.median()), levels=d.y.nunique(), low=d.y.min(), high=d.y.max(), accuracy=round(d.correct.mean(), 3),
                        evidence=" ".join(c[3:] for c in d if c.startswith("ev_") and not c.startswith("ev_abs_")), sessions=d.groupby("person").session.nunique().median() if "session" in d else 1)
        except ValueError as e: row |= dict(use=False, reason=str(e))
        rows.append(row)
    t = pd.DataFrame(rows); t["domain"] = t.domain.map(lambda x: "perception" if x == "Perception" else "memory" if x == "Memory" else "other")
    # split by lab, made before any decomposition: labs whose data had been analysed before (Part 7), plus labs drawn at random up to a quarter
    labs = np.array(sorted(t.lab[t.use].unique())); seen = ["haddara", "kantner", "siedlecka"]; rest = np.random.default_rng(2026).permutation([x for x in labs if x not in seen])
    dev = set(seen) | set(rest[:round(len(labs) / 4) - len(seen)]); t["part"] = np.where(~t.use, "", np.where(t.lab.isin(dev), "development", "confirmation"))
    return t


if __name__ == "__main__":
    t = table(sys.argv[1]); t.to_csv(HERE / "datasets.csv", index=False); print(t.use.value_counts().to_string()); print(t.reason.value_counts().to_string())
