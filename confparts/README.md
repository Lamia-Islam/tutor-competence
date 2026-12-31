# confparts

**What is a confidence rating made of?** When someone says how sure they are, part of the rating is about this answer and part is about the person. `confparts` splits any set of repeated confidence ratings into

- **evidence**: what was observed about the answer (correct or not, difficulty, condition, item);
- **stable level**: what a person's ratings share even when far apart;
- **drift**: a personal level that changes over many trials, or weeks;
- **carry-over**: what spills from one rating to the next;
- **remainder**: everything else, including noise.

## Use

```bash
pip install "git+https://github.com/Lamia-Islam/tutor-competence@confidence-tool#subdirectory=confparts"
```

```python
from confparts import simulate, decompose, reading

data = simulate(people=60, trials=300)      # or your own table, one row per rating
result = decompose(data, person="person", confidence="confidence", time="trial", evidence=["correct"])
print(result)
result.reliability([10, 25, 50, 100])       # how repeatable is a person's average of n ratings?
reading(data, "person", "confidence", "correct")    # does subtracting a person's usual rating help?
```

| Your data | Option |
|---|---|
| Months of practice or a diary | `scale=DAYS`, with `time` in days |
| Several topics or tasks | `context="topic"` compares only ratings in different topics |
| The same questions for many people | `item="question"` removes each question's usual rating |
| Blocks or sessions | `run="block"` compares only ratings in the same block |
| Pupils in classes | `cluster="class"` widens the intervals accordingly |
| Your own time bins | `scale=Scale(edges, anchors, parts, labels)` |

With the trial scale, plan at least 150 ratings per person. Below 20 people the intervals are rough, and the result says so.

## Reference values

From the Confidence Database (Rahnev et al., 2020): 81 datasets, 44 labs, 5,195 people. The method was developed on 27 other datasets and the predictions were committed first (`study/PROTOCOL.md`).

| % of rating variance | Experiments: mean [95% CI] | Middle 80% of datasets | School maths (Eedi, over months) |
|---|---|---|---|
| Evidence | 11.3 [8.6, 14.0] | 3–25 | 16.4 [14.2, 18.6] |
| Stable level | 20.2 [17.0, 23.4] | 7–36 | 21.3 [17.9, 24.8] |
| Drift | 5.5 [4.5, 6.6] | 2–11 | 7.1 [3.7, 10.6] |
| Carry-over | 9.5 [8.0, 10.9] | 3–16 | 7.1 [3.6, 10.5] |
| Remainder | 53.4 [49.9, 56.9] | 36–70 | 48.1 [44.4, 51.9] |

*Stable* and *drift* have different time spans in the two columns: 100+ trials against 90+ days, and tens of trials against weeks to months. The school column adds a session part of −0.1 [−3.2, 3.1].

| | Prediction | Result in the confirmation labs | |
|---|---|---|---|
| T1 | Person (stable + drift) minus evidence | 14.5 [9.0, 19.9] points | supported |
| T2 | Drift; after removing personal reactions to conditions | 5.5 [4.5, 6.6]; 3.8 [2.9, 4.7] | supported |
| T3 | Carry-over; minus drift | 9.5 [8.0, 10.9]; 3.9 [2.5, 5.4] | supported |
| T4 | Gain in AUROC from subtracting a person's usual rating | 0.011 [0.005, 0.016]; school −0.051 [−0.057, −0.046] | supported |
| T5 | Gain against the correlation between people's confidence and accuracy | rank correlation −0.74 [−0.83, −0.61] | supported |
| T6 | Forecast against observed agreement of first and last 25 ratings | correlation 0.76; observed 0.07 lower | supported |

**Should you subtract a person's usual rating?** Look at the correlation between people's average confidence and average accuracy. Subtracting tended to help below about 0.43 [0.32, 0.66] and to hurt above. In the school data it is 0.57, and subtracting hurts.

**How many ratings?** The average forecast reliability of a person's mean is 0.50 for 10 ratings, 0.61 for 25, 0.67 for 50, 0.73 for 100 and 0.80 for 200. Treat the forecast as optimistic by about 0.07.

## Limits

- The parts are defined by time and not by cause. A stable level can be true confidence, ability or a habit of using the scale.
- Evidence covers only what the dataset records. Unrecorded difficulty lands in the remainder, or in carry-over if it changes slowly.
- Drift in experiments includes practice, tiredness and blocked conditions. Removing personal reactions to conditions lowers it by about a third.
- Coarse scales add noise, so shares from a 2-point and a 100-point scale are not strictly comparable.

## Reproduce

```bash
python study/load.py "<unzipped database folder>"
python study/run.py "<unzipped database folder>" confirmation
python study/robust.py "<unzipped database folder>"
```

Data: [osf.io/s46pr](https://osf.io/s46pr/). The Eedi data are licensed CC BY-NC-ND 4.0 and are not included; only summary numbers are.

## Licence

The code in this folder is under the MIT licence (see `LICENSE`). The datasets keep their own licences.
