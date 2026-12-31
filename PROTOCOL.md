# Protocol: noise and correction checks on new data and new tutors

Written 31 December 2026, before running any check below on these settings.

**Question.** When a tutor meets learners from a new school, how much of its apparent unreliability is misreading and how much is response noise, and which correction from the first 5 answers helps?

**Settings.** ASSISTments 2009 (8 held-out schools) and ASSISTments 2017 competition data (4 held-out schools), each with BKT, PFA (logistic regression on past successes and failures per skill) and DKT (LSTM, 5 seeds). 2009 + BKT is where the predictions came from, so it is shown but not counted. The other 5 settings are the test.

**Already known.** For all six settings we had earlier computed the AUROC of evidence and confidence, and that the BKT re-read does harm in 2017. We had not computed the accuracy baseline, the simulation, the misfit rate or the learned correction outside 2009 + BKT.

**Fixed choices.** Same as Study 1: 30 most practised skills, first 5 answers read, next 10 predicted, sequences of 8 or more answers, 15% of training learners held back as familiar learners, "unreliable" = future Brier above their 75th percentile in the fold. Misfit = |z| > 1.645 for the summed future residual. Simulated learners answer according to the fitted tutor's own predicted probabilities, 5 repeats per setting (1 per seed for DKT). Learner bootstrap, 1,000 resamples. DKT estimates are averaged over seeds.

**Predictions (new schools), and when each counts as supported**

| | Prediction | Supported if |
|---|---|---|
| N1 | Evidence is no useful improvement on accuracy of the first 5 answers for flagging unreliable sequences | upper 95% limit of AUROC(evidence) − AUROC(accuracy) < 0.02 |
| N2 | At least half of evidence's AUROC above 0.5 is response noise | (simulated − 0.5) / (real − 0.5) ≥ 0.5 |
| N3 | Real misreading exists | 95% CI of misfit rate, real − simulated, above 0 |
| C1 | Recalibration plus the early error improves the tutor | 95% CI of the Brier change below 0 |
| C2 | The early error adds to recalibration alone | 95% CI of the Brier difference below 0 |
| C3 | Fitting the learner fully to the first 5 answers does harm | 95% CI of the Brier change above 0 |

For C3, BKT refits the learner's starting knowledge as in Study 1. PFA and DKT get a maximum-likelihood shift of the logit, limited to ±3.

A prediction holds in general only if it is supported in at least 4 of the 5 test settings. All results are reported, supported or not. Schools are too few to resample, so per-school results are listed.

**DKT and 2009 data.** Some 2009 problems carry several skills and appear as several rows with the same answer. DKT predicts every row of such a problem from the history before the problem, so it never sees the answer in advance.

# Part 2: another platform (Eedi)

Written 31 December 2026, after Part 1 and before fitting any tutor on Eedi. Only counts (answers, learners, classes, ratings, time stamps) had been looked at.

**Data.** NeurIPS 2020 Education Challenge, tasks 1 and 2 (UK pupils, multiple-choice mathematics questions). 600 classes drawn at random from the 4,612 with 10–60 learners; a learner's class is the group with most of their answers. `src/prepare_eedi.py`, seed 2020.

**Differences from Part 1**
- Eedi records classes, not schools. The 600 classes are split into 5 blocks, and whole classes are held out. This is a milder change than a new school.
- Skill = finest topic. Questions with several topics are left out.
- Time is recorded to the minute, and many answers share a minute. Their order is drawn at random. As a check, results are repeated on sequences whose sixth answer came in a later minute than the fifth.
- The bootstrap resamples classes, not learners.

**Predictions.** N1–N3 and C1–C3 with the rules of Part 1, for BKT, PFA and DKT (5 seeds). N1 and N2 failed in Part 1 and are repeated as they were. A prediction holds on Eedi if it is supported for at least 2 of the 3 tutors.

**S1, asking the learner.** Some learners rated their confidence in an answer (0–100). In sequences with at least 3 of the first 5 answers rated, the mean rating is added to the correction (logit, early error). Correction weights are fitted on the held-out classes of the other 4 blocks. Prediction: the rating improves the correction (95% CI of the Brier difference below 0), for at least 2 of the 3 tutors. Learners chose whether to rate, so this describes learners who do.

# Part 3: does asking the learner really help? (Eedi, new classes)

Written 31 December 2026, after Part 2 and before looking at any rating, answer or prediction in the classes used here.

**Data.** All classes of 10–60 learners that were not among the 600 of Part 2, same 30 skills. Test sequences are those with at least 3 of the first 5 answers rated.

**Frozen correction.** Tutors are trained on all 600 Part 2 classes. The correction weights are fitted on the Part 2 held-out predictions. Nothing is fitted on the new classes. The bootstrap resamples classes (1,000).

| | Prediction | Supported if |
|---|---|---|
| F1 (main) | The learner's mean rating improves the correction (logit, early error) | 95% CI of the Brier change below 0 |
| F2 | It still does on sequences whose sixth answer came in a later minute than the fifth | same |
| F3 | The rating is about this skill, not only a confident personality: it adds to a correction that already has the learner's mean rating on earlier answers in other skills (at least 3 of them) | same |
| F4 | The rating helps find learners the tutor is too optimistic about (summed future residual z < −1.645) | 95% CI of the AUROC gain over logit and early error above 0 |

F1 is claimed only if supported for all 3 tutors (BKT, PFA, DKT with 5 seeds); F2–F4 for at least 2.
