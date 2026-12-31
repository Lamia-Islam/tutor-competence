"""Draw the Eedi sample from the NeurIPS 2020 Education Challenge release (tasks 1 and 2).

python src/prepare_eedi.py <folder with the unzipped 'data' directory>        -> data/raw/eedi.csv      (600 classes)
python src/prepare_eedi.py <folder with the unzipped 'data' directory> rest   -> data/raw/eedi_rest.csv (all other classes)
python src/prepare_eedi.py <folder with the unzipped 'data' directory> outside -> data/raw/eedi_outside.csv (learners in no group of 10-60)
The release is CC BY-NC-ND 4.0: do not redistribute it or this sample.
"""
import ast, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT, src = Path(__file__).resolve().parents[1], Path(sys.argv[1])
N_CLASSES, BLOCKS = 600, 5
cols = ["QuestionId", "UserId", "AnswerId", "IsCorrect"]
d = pd.concat([pd.read_csv(src / f, usecols=cols, dtype="int32") for f in
               ("train_data/train_task_1_2.csv", "test_data/test_public_answers_task_1.csv", "test_data/test_private_answers_task_1.csv")])
m = pd.read_csv(src / "metadata/answer_metadata_task_1_2.csv", usecols=["AnswerId", "DateAnswered", "Confidence", "GroupId"]).dropna(subset=["AnswerId"])
d = d.merge(m.astype({"AnswerId": "int32"}), on="AnswerId", validate="one_to_one")

# A learner's class is the group with most of their answers. Groups of 10-60 such learners count as classes.
main = d.groupby(["UserId", "GroupId"]).size().rename("n").reset_index().sort_values(["UserId", "n", "GroupId"], ascending=[True, False, True]).drop_duplicates("UserId")
size = main.GroupId.value_counts()
classes = np.sort(size[(size >= 10) & (size <= 60)].index.to_numpy())
rng = np.random.default_rng(2020)
pick = rng.choice(classes, N_CLASSES, replace=False)
mode = sys.argv[2] if len(sys.argv) > 2 else ""
if mode == "rest":
    pick, rng = np.setdiff1d(classes, pick), np.random.default_rng(2021)
if mode == "outside":
    pick, rng = np.setdiff1d(size.index.to_numpy(), classes), np.random.default_rng(2022)
block = {c: i % BLOCKS for i, c in enumerate(pick)}
main = main[main.GroupId.isin(pick)].set_index("UserId").GroupId
d = d[d.UserId.isin(main.index)]

# Skill = the finest topic (level 3); questions with several are left out, so no answer appears twice.
level = pd.read_csv(src / "metadata/subject_metadata.csv").set_index("SubjectId")
q = pd.read_csv(src / "metadata/question_metadata_task_1_2.csv")
q["leaf"] = q.SubjectId.map(lambda s: [i for i in ast.literal_eval(s) if level.Level[i] == 3])
q = q[q.leaf.str.len() == 1].set_index("QuestionId").leaf.str[0].map(level.Name)
d["skill"] = d.QuestionId.map(q)
d = d.dropna(subset=["skill"])
d["minute"] = pd.to_datetime(d.DateAnswered, format="ISO8601").astype("int64")
d["tie"] = rng.random(len(d))        # order within a minute is not recorded
d = d.sort_values(["UserId", "minute", "tie"])
d["cls"], d["school"] = d.UserId.map(main), d.UserId.map(main).map(block)
d = d.rename(columns=dict(UserId="user", IsCorrect="correct", Confidence="rating", QuestionId="question"))
d[["user", "cls", "school", "skill", "minute", "correct", "rating", "question"]].to_csv(ROOT / f"data/raw/eedi{'_' + mode if mode else ''}.csv", index=False)
print(f"{len(classes)} classes to draw from; sample: {len(d)} answers, {d.user.nunique()} learners, {d.cls.nunique()} classes")
