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

# Part 4: is asking worth more for learners the tutor does not know? (Eedi, learners outside normal classes)

Written 31 December 2026, after Part 3 and before looking at any answer or prediction of the learners used here. Only counts had been looked at.

**Data.** Test: the 28,644 learners whose main group has fewer than 10 or more than 60 learners, untouched so far. Every sequence with at least 2 answers whose first answer was rated. History = number of earlier answers on any topic: 0, 1–9, 10–49, 50 or more.

**Task.** After one answer in a skill, predict the second. This is the cheapest form of asking: one rating.

**Frozen correction.** Tutors as in Part 3. For each history group, weights are fitted on the Part 3 classes: tutor logit, error on the first answer and accuracy on all earlier answers, with or without the rating of the first answer. The bootstrap resamples groups of up to 60 learners as wholes, and learners one by one in larger groups (2,000).

| | Prediction | Supported if |
|---|---|---|
| G1 (main) | For learners with no history, the rating improves the prediction | 95% CI of the Brier change below 0 |
| G2 (main) | The rating is worth more with history 0–9 than with 50 or more | 95% CI of the difference in Brier change below 0 |
| G3 | The overall gain is not only due to who chooses to rate: it remains after weighting rated sequences to look like all sequences (inverse probability of rating, from first answer, tutor logit, history, earlier accuracy, topic and month; weights capped at their 99th percentile) | 95% CI below 0 |
| G4 | It also remains among learners who rate at least 80% of their answers, who do not pick which answers to rate | 95% CI below 0 |

G1 and G2 are claimed only if supported for all 3 tutors; G3 and G4 for at least 2. Weighting can only correct for what is measured.

# Part 5: can the gain be made larger? (question difficulty and record in other topics)

Written 31 December 2026, after Part 4 and after developing the correction on the 600 Part 2 classes, before running it on any setting below.

**Why.** The correction of Parts 1–4 improves the Brier score by 2% at most. It ignores how hard each question is and how the learner did in other topics.

**New correction.** A logistic model with 4 inputs: the tutor's logit; the difficulty of the question against its topic (smoothed success rate of training learners); the learner's error on the first 5 answers after allowing for difficulty; the learner's difficulty-adjusted record in other topics up to the fifth answer. `src/context.py` is fixed from here on. On the development classes it improved the Brier score by 7–10%. A boosted-tree version was hardly better, so the simple one is used.

**Tests**
- *Eedi, new learners.* 15,000 learners drawn from the Part 3 classes, excluding everyone whose sequences were used in Parts 3 and 4 (so these are learners who rarely rate). Tutors, difficulties and weights come from the 600 Part 2 classes; nothing is fitted on the new learners. Classes are resampled.
- *ASSISTments 2009 and 2017.* Held-out schools as in Part 1, with difficulties from training learners and weights from the familiar learners of each fold. These schools were used in Part 1, but never with this correction. Learners are resampled.

Changes are given in % of the tutor's Brier score.

| | Prediction | Supported if |
|---|---|---|
| L1 (main) | The new correction beats the old one (tutor logit, early error) | 95% CI of the change below 0 |
| L2 | It improves the tutor by more than 5% | 95% CI entirely below −5% |
| L3 | Knowing the learner adds to knowing the question: the full correction beats tutor logit and difficulty alone | 95% CI below 0 |
| L4 | The tutor is still needed: the full correction beats one without the tutor's logit (difficulty, share correct, record) | 95% CI below 0 |
| L5 | Better predictions do not remove misreading: the share of misread sequences stays above chance after the correction | 95% CI of the excess over chance above 0 |
| L6 | (ASSISTments) The gain is not carried by one school: the new correction beats both the tutor and the old correction in every held-out school | all schools |

There are 9 settings (3 datasets, 3 tutors). L1 and L3 are claimed only if supported in all 9; the others are reported as counts. On the development classes the misread share did not fall, which is where L5 comes from.

# Part 6: where does a learner's confidence come from? (Eedi, pilot)

Written 31 December 2026, after exploring the 600 development classes and before computing any feature or model of this part on the test classes. The ratings of the test classes are **not** untouched: Parts 3 to 5 used them to predict answers. They have not been used as an outcome before. This is therefore a pilot with frozen weights, not a clean confirmation.

**Question.** Is a rating built from evidence on the topic (local), from the learner's record in other topics (global), or from habit?

**Data.** Development: raters in the 600 Part 2 classes. Test: raters in all other classes of 10–60 learners. All topics. Every feature uses answers from strictly earlier minutes, apart from the rated question itself. BKT and question difficulty come from development learners who never rated.

**Models of the rating** (least squares, weights frozen on development). *Question*: right or wrong, difficulty, their product. *Local*: + BKT logit for the topic. *Global*: + difficulty-adjusted record in other topics. *Both*. *Habit*: question + mean and last of the learner's earlier ratings. *All*. Lines need 10 earlier answers in other topics and 3 earlier ratings. *Practised*: topic met before. *New topic*: never met. Each learner counts equally; results per answer are also reported. Intervals resample classes (2,000).

| | Prediction | Supported if |
|---|---|---|
| M1 (main) | On new topics, the global record adds to local evidence | 95% CI of the gain in R² above 0 |
| M2 | On practised topics, local evidence adds to the global record | same |
| M3 | Habit explains more than local and global evidence together, on practised and new topics | same, both |
| M4 | Performance still adds to habit, on practised and new topics | same, both |
| M5 (main) | Confidence follows experience: within a learner, on new topics, the 20 answers in other topics just before the rating matter more than the 20 just after | 95% CI of the difference in slopes above 0 |
| M6 | Learners lean on their own record, relative to question difficulty, more than success warrants | 95% CI of the difference in ratios above 0 |

M5 is the test that matters for a theory of confidence. If before and after count the same, the link between performance and confidence is a stable or slowly changing trait, not learning from recent results. On the development classes M1 to M4 pass, and M5 and M6 do not (M5 difference 0.007 [−0.041, 0.049]; M6 0.14 [−0.05, 0.34]).

# Part 7: does seeing a result change the next confidence rating? (Confidence Database, assigned feedback)

Written 31 December 2026, after Part 6 and its exploratory follow-up, and before looking at any response or rating in the datasets below. Seen so far: readme files, column names, group sizes and trial counts. The analysis (`src/feedback.py`) was checked on simulated people only.

**Why.** M5 of Part 6 failed and stays failed. On Eedi the time at which learners see a result is unknown, and familiarity can imitate an effect of results. This is a **new, narrower prediction**: a result a person sees moves their next rating in the same task. When feedback is assigned at random, skill, drift and familiarity are alike in both groups.

**Data.** Main: Haddara & Rahnev 2022, Experiment 1, task 1 (443 people, 225 given feedback at random, 330 trials). Replications: Haddara & Rahnev 2022, Experiment 2 (75 people, 7 days); Kantner & Lindsay 2010, Experiment 4 (78 people, recognition memory); Siedlecka et al. 2019 (37 people, both conditions each). The Siedlecka readme already reports this effect, on ratings of visual clarity, so that one is a check of the method and not new evidence.

**Measure.** Per person, least squares of the rating (scaled 0–1) on the previous result, given the current result, the previous rating and trial number. Everyone with at least 50 usable trials is kept; a check drops people under 55% correct. Intervals resample people (5,000).

| | Prediction | Supported if |
|---|---|---|
| R1 (main) | The previous result matters more with feedback than without | 95% CI of the difference above 0 in the main study |
| R2 | This is not a general difference between groups: the next result, which nobody has seen, does not show it | 95% CI of that difference includes 0, and past minus future differs between groups with 95% CI above 0 |
| R3 | R1 holds in other studies | same as R1, reported per study |
| R4 | The effect of the last five results together is larger with feedback | 95% CI above 0 |
| R5 | Global confidence: in a second task without feedback, people who did well in the first are more confident, given their accuracy in the second, and more so if they had seen their results | 95% CI of the difference in slopes above 0 |

In simulations with these group sizes, R1 finds an effect of 0.01 in 92% of runs and none when there is none. The replications are much smaller, and the power of R5 was not computed. All results are reported, supported or not. There is no further round of changes to this test after the run.

# Part 8: what is a pupil's confidence rating made of, and how should it be read? (Eedi)

Written 31 December 2026, after developing `src/timescales.py` on all classes used so far (33,593 raters) and before computing any rating-based quantity of this part on the test learners.

**Gap.** Confidence is known to carry over from trial to trial and to have a stable personal level, mostly in laboratory sessions or over some weeks. In our search we found no study that separates these parts in pupils' everyday work over months, or that asks what they mean for reading a rating.

**Data.** Test: raters outside normal classes (`eedi_outside.csv`, 6,580 raters). Part 4 used the rating of the first answer in a topic to predict the second answer; no rating has been studied as an outcome. Counts and times have been looked at: 524 learners have at least 5 pairs of ratings in different topics at each of the four distances used below.

**Measure.** Ratings are cleaned of the question (difficulty, right or wrong, its usual rating), with weights frozen on the used classes. Covariance is then taken between ratings by the same learner in different topics, by time apart. *Trait*: 90 days or more. *Drift*: 1–7 days minus 90+. *Session*: 5–60 minutes minus 1–7 days. *Carry-over*: under 5 minutes minus 5–60 minutes. Shares are of the total rating variance. Intervals resample classes (learners in groups above 60). With ratings shuffled within learners, drift, session and carry-over are zero on the used classes.

| | Prediction | Used classes | Supported if |
|---|---|---|---|
| H1 (main) | Confidence has a stable part: trait above 0 | 18.9% | 95% CI above 0 |
| H2 (main) | The personal level drifts over weeks to months: drift above 0, also after removing the learner's performance | 8.0%, 7.9% | both 95% CI above 0 |
| H3 | Short carry-over between topics | 6.7% | 95% CI above 0 |
| H4 | Taking away a learner's usual rating makes the bare rating a worse sign of a correct answer | AUROC −0.050 | 95% CI below 0 |
| H5 | With difficulty and performance known, the rating improves the prediction of a correct answer | Brier −6.7 ×10⁻³ | 95% CI below 0 |
| H6 | Knowing the learner's usual rating as well improves it further | Brier −0.9 ×10⁻³ | 95% CI below 0 |

The session part (2.3% on the used classes) is reported but not tested: the sample is too small for it. All results are reported, supported or not.
