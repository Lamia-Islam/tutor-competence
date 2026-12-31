# When tutors misread learners

A pilot study and interactive dashboard: can an adaptive tutor tell, from a learner's first few answers, when its own reading of that learner is about to go wrong?

**Status:** pilot, in progress (updated December 2026).

> **Correction, December 2026.** The first version of this README said the tutor "can notice it is reading a learner badly" and that the answers it already has "cannot fix that". Follow-up checks do not support either claim. Much of what the scores detect is learners who are hard to predict, not learners the tutor misreads, and a small learned correction from the same answers does help. Findings 1, 2 and 4 are rewritten and finding 5 is new. The dashboard in `docs/` shows the corrected results.

**Live dashboard:** https://lamia-islam.github.io/tutor-competence/ (served by GitHub Pages from `/docs`).

This is the learning-systems version of a question I have asked in four earlier settings (driver monitoring, hospital shift, segmentation benchmarks, multi-robot search): *does the model know when it is out of its depth?*

## Setup

- **Data:** ASSISTments 2009–2010 skill-builder (public), 30 most-practised skills, 19,531 learner–skill sequences, 2,368 learners.
- **Tutor:** Bayesian Knowledge Tracing per skill, maximum-likelihood fit.
- **Protocol:** leave-one-school-out over the 8 largest schools. The tutor reads the first 5 answers of a sequence and predicts the next 10.
- **Unreliable:** future Brier score above the 75th percentile of familiar (in-distribution) learners.
- **Competence scores, from the first 5 answers only:**
  - *confidence*: the tutor's own certainty about the next answer, `|p − 0.5| × 2`
  - *evidence*: mean log-likelihood the tutor gave the answers it has already seen

## Results (held-out schools)

| | Evidence | Confidence |
|---|---|---|
| AUROC, flag unreliable sequences (new schools) | **0.65** [0.63, 0.66] | 0.61 [0.59, 0.62] |
| Same, familiar learners | 0.65 | 0.67 |
| AUROC, tell new-school learners from familiar ones | 0.52 | 0.54 |

1. **Detection.** Evidence flags unreliable sequences better than the tutor's own confidence in new schools, in 5 of 8 schools. It does no better than the simplest baseline, the share of the first 5 answers that were correct (AUROC 0.646 vs 0.649; 95% CI of the difference −0.015 to 0.009).
2. **Shift.** Neither score detects the school change (≈ chance), and the overall unreliable rate is the same in new and familiar schools.
3. **Gating.** A threshold set to flag 20% of familiar learners flags 11%–46% in new schools. Some schools are small (one has 148 sequences), so part of this spread is sampling noise.
4. **Acting.** Changes in future Brier score, ×10⁻³; negative is better:

   | Action, using the same 5 answers | Change | 95% CI |
   |---|---|---|
   | Re-read: refit the learner's starting knowledge | +3.04 | 2.53 to 3.58 |
   | Recalibrate the tutor, no learner information | −0.23 | −0.45 to −0.02 |
   | Recalibrate, plus the tutor's early error on this learner | −1.69 | −2.13 to −1.31 |

   Re-reading does harm, most of all for flagged learners (+7.9 for evidence flags), and shrinking it only reduces the harm (`results/shrinkage_check.json`). The correction learned on familiar learners helps in new schools, but the gain is about 1% of the Brier score. Without the largest school it is −0.88 (−1.44 to −0.36), and one school of the 8 gets slightly worse, with an interval that includes zero.
5. **Misreading or noise?** I simulated learners from the fitted tutor model itself, so the tutor reads them correctly by construction. Evidence still reaches AUROC 0.61 on them (0.65 on real learners), so a high future Brier score is not by itself a sign of a misread learner. Real misreading does exist: the tutor's later predictions are off by more than chance would usually allow (|z| > 1.645) in 14.2% of real sequences and 8.1% of simulated ones. Evidence detects those only weakly (AUROC 0.55, against 0.60 for simple accuracy).

Findings 4 (the two recalibration rows) and 5 come from `src/noise_check.py`. They were designed after seeing the first results, so they are exploratory. The replication below tests them.

## Replication: second dataset, three tutors

The predictions and the rule for judging them were committed in `PROTOCOL.md` before the runs. Test settings: 2009 with PFA and DKT, and the ASSISTments 2017 data with BKT, PFA and DKT (5 seeds). The full table is in `results/replication.md`.

| Prediction | Supported | |
|---|---|---|
| Real misreading exists | 5 of 5 | 11.0–12.7% of sequences misfit, against 7.4–9.4% by chance |
| Fitting the learner fully to 5 answers does harm | 5 of 5 | for PFA and DKT this is a crude logit shift, so the size of the harm says little |
| Recalibration plus the early error helps | 4 of 5 | Brier −0.8 to −3.0 ×10⁻³; worse for PFA on 2009 (+0.25) |
| The early error adds to recalibration alone | 4 of 5 | −0.2 to −1.9 ×10⁻³; worse for PFA on 2009 (+0.29) |
| At least half of evidence's signal is noise | 3 of 5 | **does not hold in general** |
| Evidence is no better than simple accuracy | 2 of 5 | **does not hold in general**: true on 2009, but on 2017 accuracy is at or below chance (0.45–0.49) and evidence is better (0.53–0.58) |

Findings 1 and 5 above therefore describe 2009, not tutors in general. No score detects real misreading well in any setting (AUROC at most 0.61).

## Another platform: Eedi

Part 2 of `PROTOCOL.md`, also committed before the runs: 600 classes and 10,077 evaluated learners from the UK platform Eedi, holding out whole classes, with intervals that resample classes. Full tables: `results/eedi.md`, and `results/eedi_ordered.md` for the check on sequences with a clear time order.

| Prediction | Tutors (of 3) | |
|---|---|---|
| Real misreading exists | 3 | 10.2–12.7% of sequences misfit, against 8.2–8.4% by chance |
| Fitting the learner fully to 5 answers does harm | 3 | |
| Recalibration plus the early error helps | 2 | BKT −1.15, DKT −0.55 ×10⁻³; PFA −0.17, interval includes zero |
| The early error adds to recalibration alone | 2 | BKT −0.35, DKT −0.49 ×10⁻³; nothing for PFA |
| **The learner's own confidence rating adds to the correction** | 3 | −0.27 to −0.60 ×10⁻³; 2 of 3 in the time-order check (DKT interval includes zero) |
| At least half of evidence's signal is noise | 3 | passes the rule, but for BKT and PFA the simulated value is above the real one, so the ratio is not a real share |
| Evidence is no better than simple accuracy | 1 | 2 of 3 in the time-order check; still not a general result |

The rating result covers 5,671 sequences from 1,883 learners who chose to rate their answers. The gains are small everywhere (at most 0.6% of the Brier score on Eedi).

**Across all three datasets:** real misreading exists in all 9 settings (dataset and tutor pairs), and trusting 5 answers fully does harm in all 9. A small learned correction helps BKT and DKT in every dataset but PFA only in one of three. No single score picks out the misread learners well (AUROC at most 0.61).

## Does asking the learner help? New classes, frozen correction

Part 3 of `PROTOCOL.md`, committed before the run. Tutors and correction weights come from the 600 classes above; the test is on 11,794 other learners in 1,462 classes who rated at least 3 of their first 5 answers. Full table: `results/rating.md`. Brier changes are ×10⁻³.

| Prediction | BKT | PFA | DKT | |
|---|---|---|---|---|
| F1 The rating improves the correction | −0.70 | −0.55 | −0.30 | **confirmed**, all intervals below 0 |
| F2 Same with a clear time order | −0.69 | −0.52 | −0.28 | supported |
| F3 It adds beyond the learner's ratings in other skills | +0.01 | 0.00 | −0.11 | **not supported** (DKT only) |
| F4 It helps find learners the tutor is too optimistic about (AUROC gain) | +0.057 | +0.042 | +0.016 | supported, but AUROC only reaches 0.59–0.61 |

F3 suggested that the rating mostly says "I am good at maths". A follow-up, added after seeing Part 3 and therefore exploratory (`results/rating_ability.json`, 7,237 learners with enough earlier answers), adds the learner's accuracy in other skills:

| Added to the correction | BKT | PFA | DKT |
|---|---|---|---|
| Rating | −0.60 | −0.46 | −0.21 |
| Accuracy in other skills | −4.95 | −3.71 | −0.34 |
| Rating, once accuracy in other skills is known | −0.17 | −0.14 | −0.13 |

For BKT and PFA, about 70% of what the rating offers is general ability, which the learner's record already shows. What is left is small (under 0.1% of the Brier score) but its interval excludes zero for all three tutors. This raised the question of whether asking is worth more for learners without a record, tested next.

## Is asking worth more for unknown learners?

Part 4 of `PROTOCOL.md`, committed before the run. One rating after one answer, predicting the second answer, on 4,135 raters from a part of Eedi not used before (learners outside groups of 10–60). The correction already has the learner's accuracy on all earlier answers. Brier changes ×10⁻³; full table with intervals: `results/cold_start.md`.

| | BKT | PFA | DKT | |
|---|---|---|---|---|
| All rated sequences | −1.34 | −1.30 | −0.92 | all intervals below 0 |
| G1 No history at all | −1.89 | −1.58 | −1.64 | 2 of 3 (PFA interval reaches +0.14); 3 were required, so **not claimed** |
| G2 Worth more with short than long history | −0.36 | −0.40 | 0.00 | **not supported**, intervals are wide |
| G3 After weighting for who chooses to rate | −1.20 | −1.10 | −0.81 | supported |
| G4 Learners who rate at least 80% of answers | −1.45 | −1.42 | −0.92 | supported |

So the gain does not come only from the measured differences between those who rate and those who do not, but there is no evidence that it is larger for new learners. It is about 0.5–0.7% of the Brier score after one answer.

**Finding misread learners with every signal at once** (exploratory, `results/detector.json`). A boosted-tree detector trained on other classes, using scores, topic, record and rating together, reaches AUROC 0.65 (BKT), 0.63 (PFA) and 0.57 (DKT) for misreading, against 0.49–0.56 for the single scores. In its top tenth, 15–25% of sequences are misread, against 10–13% overall. Better, still far from reliable for single learners.

## Making the gain larger: question difficulty and the learner's record

Part 5 of `PROTOCOL.md`, committed before the test. The corrections above see only five answers and improve the Brier score by 2% at most. The stronger one is still a logistic model, with four inputs: the tutor's logit, the question's difficulty against its topic, the learner's difficulty-adjusted error on the first 5 answers, and their difficulty-adjusted record in other topics. It was developed on the 600 Eedi classes, then fixed. The Eedi test uses 15,000 other learners (54,004 sequences, 3,205 classes). Changes are in % of the tutor's Brier score; intervals are in `results/stronger.md`.

| | BKT | PFA | DKT |
|---|---|---|---|
| Eedi, new learners: old → new correction | −0.4 → **−9.8** | 0.0 → **−9.2** | −0.2 → **−7.2** |
| ASSISTments 2009 | −1.0 → **−4.5** | +0.1 → **−2.8** | −1.7 → **−4.8** |
| ASSISTments 2017 | −0.4 → **−8.8** | −0.4 → **−8.8** | −0.4 → **−6.3** |

| Prediction | Supported | |
|---|---|---|
| L1 The new correction beats the old one | 9 of 9 | |
| L2 It improves the tutor by more than 5% | 6 of 9 | not on ASSISTments 2009 |
| L3 Knowing the learner adds to knowing the question | 9 of 9 | 1.5–3.4% |
| L4 The tutor's own prediction is still needed | 9 of 9 | 1.0–6.4% |
| L5 Misreading stays above chance after the correction | 9 of 9 | 11.1–14.1% of sequences, against 8.4–9.4% by chance |
| L6 It helps in every held-out school | 3 of 6 | all of 2017; not 2009 |

What this does and does not show:
- On Eedi and ASSISTments 2017 most of the gain comes from question difficulty. That idea is well known (item response theory); these three tutors ignore it, and a tutor that already models it would gain less. None was tested here.
- **Better predictions are not better self-knowledge.** The misread share does not fall. On the new Eedi learners it rises, by 0.7 to 2.2 points.
- In 2009, school 5307 gets worse with all three tutors (+2.4 to +7.8%). Its 148 learners each have a single sequence and no record in other topics, and its questions were easier for them than estimated. School 5448 also gets worse with PFA and DKT.
- Chance here is computed from the predicted probabilities directly, so it differs slightly from the simulated learners in Parts 1 and 2.
- The learner's rating still adds something on top (exploratory, Part 3 learners, `results/rating_context.json`), but only 0.06–0.10% of the Brier score.

**Next:** an experiment in which learners are asked, instead of choosing, to rate. Logged data cannot settle that.

## Reproduce

```bash
pip install -r requirements.txt
mkdir -p data/raw
curl -L -o data/raw/as.csv https://raw.githubusercontent.com/CAHLR/pyBKT-examples/master/data/as.csv
python src/run_experiment.py   # ~2 min
python src/analyse.py
python src/shrinkage_check.py
python src/noise_check.py      # under a minute

# replication (needs `pip install torch` for DKT; about 25 min on 4 cores)
curl -L -o data/raw/as2017.csv "https://media.githubusercontent.com/media/SajanHirusha/resource3/master/Released%20Full%20Dataset/anonymized_full_release_competition_dataset.csv"
python src/tutors.py as2017 dkt 0 0    # dataset, tutor, fold, seed; repeat for all folds (2009: 0-7, 2017: 0-3) and DKT seeds 0-4
python src/replicate.py as2017 dkt     # once per dataset and tutor

# Eedi: download the NeurIPS 2020 Education Challenge data (CC BY-NC-ND 4.0) and unzip it
curl -L -o eedi.zip https://dqanonymousdata.blob.core.windows.net/neurips-public/data.zip
python src/prepare_eedi.py <unzipped data folder>
python src/tutors.py eedi dkt 0 0      # folds 0-4, DKT seeds 0-4
python src/replicate.py eedi dkt       # and again with a third argument: ordered

python src/replicate.py                # combines everything

# ratings on new classes
python src/prepare_eedi.py <unzipped data folder> rest
python src/confirm_rating.py dkt 0     # bkt 0, pfa 0, dkt 0-4
python src/confirm_rating.py
python src/rating_or_ability.py
python src/prepare_eedi.py <unzipped data folder> outside
python src/cold_start.py dkt 0         # bkt 0, pfa 0, dkt 0-4; at most 2 at a time with 16 GB memory
python src/cold_start.py
python src/detector.py

# stronger correction
python src/stronger.py predict dkt 0   # bkt 0, pfa 0, dkt 0-4
python src/stronger.py score new dkt   # new, as2009, as2017 for each tutor
python src/stronger.py
python src/rating_context.py dkt       # each tutor, then once without arguments
python src/build_site.py               # writes docs/index.html
```

A clean re-run reproduces `results/summary.json`, `results/shrinkage_check.json` and `docs/index.html` exactly (checked 20 November 2026). Two runs of `src/noise_check.py` gave the same `results/noise_check.json` (31 December 2026).

## Data and citation

ASSISTments 2009–2010 skill-builder data, downloaded from the pyBKT examples mirror above; the raw file is not redistributed here. If you use the data, cite:

Feng, M., Heffernan, N. T., & Koedinger, K. R. (2009). Addressing the assessment challenge with an online system that tutors as it assesses. *User Modeling and User-Adapted Interaction*, 19(3), 243–266.

Eedi data: Wang, Z., et al. (2020). Instructions and guide for diagnostic questions: The NeurIPS 2020 Education Challenge. arXiv:2007.12061. The sample is not redistributed here.

## Files

- `src/bkt.py`: vectorised BKT (fit, forward filter, per-learner prior refit)
- `src/run_experiment.py`: leave-one-school-out run, writes `results/sequences.csv`
- `src/analyse.py`: metrics, bootstrap CIs, dashboard data
- `src/shrinkage_check.py`: robustness check for the re-reading action
- `src/noise_check.py`: simulated-learner check, accuracy baseline and learned correction
- `src/data.py`, `src/tutors.py`, `src/replicate.py`: replication on three datasets and three tutors
- `src/prepare_eedi.py`: draws the Eedi sample
- `src/confirm_rating.py`, `src/rating_or_ability.py`: learner confidence ratings on new classes
- `src/cold_start.py`, `src/detector.py`: ratings by length of history; combined detector
- `src/context.py`, `src/stronger.py`, `src/rating_context.py`: correction with question difficulty and record in other topics
- `src/build_site.py`: injects results into `docs/template.html` → `docs/index.html`

## Limits

The 2017 file is a third-party copy of the public release. More than half of the new-school sequences in each ASSISTments dataset come from one school. Learners on Eedi chose whether to rate. Weighting for this (G3) corrects only for what is recorded. Eedi has classes but no schools, so it tests a milder change, and many of its answers share a time stamp. For ASSISTments, confidence intervals resample learners, not schools, so they do not show how results would vary across other schools. The simulation shows how much noise alone can explain for this tutor model; it is not an exact split of noise and misreading.

Lamia Islam · PUST

## Where does a learner's confidence come from? (pilot)

Part 6 of `PROTOCOL.md`: weights frozen on the 600 development classes, tested on 1.31 million rated answers from 29,037 learners in 2,112 other classes. These classes' ratings had been used in earlier parts to predict answers, so this is a pilot, not a clean confirmation. Tables: `results/confidence.md`.

| Rating variance explained, % (each learner counts equally) | Practised topics | New topics |
|---|---|---|
| This question: right or wrong, difficulty | 13.2 | 12.9 |
| + evidence on the topic (local, BKT) | 14.9 | 13.7 |
| + record in other topics (global) | 14.4 | 14.3 |
| + both | 15.4 | 15.1 |
| Question + the learner's earlier ratings (habit) | 35.0 | 31.1 |
| Everything | 35.1 | 31.6 |

- **Local and global evidence each add something, but little** (0.4 to 1.5 points; M1, M2 supported). Habit explains far more (M3), and performance adds at most 0.5 points to it (M4).
- **No sign that confidence follows recent results** (M5, the main test, **not supported**). Within a learner, the 20 answers *after* a rating relate to it as strongly as the 20 before (difference −0.014 [−0.032, 0.003]).
- **Learners lean on their own record slightly more than success warrants** (M6 supported: ratio 1.12 in confidence, 1.04 in success, difference 0.09 [0.02, 0.16]).

Checks on M5, added after seeing it fail and so exploratory (`results/confidence_check.json`): whichever window is closer in time matters more, before or after, which fits a slowly drifting state. With windows at similar distances the difference is 0.015 [−0.018, 0.045]. A planted effect of 0.05 is detected and one of 0.03 is not, so a small effect of recent results cannot be ruled out.

Limits: learners chose when to rate, there is no neural data, and the data do not show when learners saw whether they were right.

### Follow-up: a better test of whether results shape confidence (exploratory)

M5 failed and stays failed. Its 20 answers spanned a median of about a week, so the follow-up looks at the hour around a rating. It was designed on the data of Part 6 and is **not confirmed** (`src/confidence_time.py`, `results/confidence_time_exploratory.json`).

- **Same topic, within the hour:** past results relate to a rating more than future ones do (slopes 0.194 and 0.120). Correctness shows a gap too (0.386 and 0.314), so part of this is changing skill. Set against correctness, the past still weighs extra (index 0.121 [0.097, 0.144]). In simulations, learners whose confidence only grows with familiarity give 0.111, so this index alone proves nothing about results.
- **First two answers ever in a topic:** result 1 on rating 2, against result 2 on rating 1. Familiarity does not produce a gap here in simulations (0.003, standard error 0.003). Real gap: 0.009 [0.002, 0.016], 80,025 pairs. It is small and not robust: near zero when the two answers are more than 5 minutes apart, and its interval includes zero when the two questions are similarly hard.
- **Other topics:** no clear extra weight on the past (index 0.053 [−0.011, 0.116]).

The untouched Eedi learners hold only about 10,000 such pairs, which gives 15% power for a gap of 0.009. About 92,000 would be needed for 80%. Their answers and ratings were therefore left unanalysed. A confirmation needs other data, ideally with feedback at a known time.

### Does seeing a result change confidence? (assigned feedback, protocol fixed first)

Part 7 of `PROTOCOL.md`, on the open Confidence Database. This is a new, narrower prediction than M5, which stays failed. Slopes are on a 0–1 rating scale; the difference is feedback minus no feedback. Tables: `results/feedback.md`.

| | Prediction | Result | |
|---|---|---|---|
| R1 (main) | The previous result matters more with feedback (443 people, assigned at random) | 0.020 [0.011, 0.028] | **supported** |
| R2 | The next, unseen result shows no such difference | 0.011 [0.003, 0.019]; past minus future 0.009 [−0.002, 0.020] | **not supported** |
| R3 | R1 holds elsewhere | Haddara 2: 0.010 [0.002, 0.017]; Siedlecka: 0.022 [0.006, 0.039]; Kantner: 0.024 [−0.004, 0.053] | 2 of 3 |
| R4 | The last five results together matter more with feedback | 0.049 [0.031, 0.067] | supported |
| R5 | Seeing results in one task shapes confidence in a second task | 0.073 [−0.462, 0.651] | not supported; too imprecise to say |

R2 matters: about half of the one-step effect also appears for a result nobody had seen, so R1 alone does not isolate an effect of seeing results. The cause is unknown. One guess, that recent results predict the next one, was checked and does not explain it (`results/feedback_check.json`). In that same exploratory check, the last five results still outweigh the next five in the main study (0.031 [0.005, 0.056]) and in Kantner's memory task (0.129 [0.040, 0.225]), but not clearly in the other two.

Siedlecka et al. had already reported the effect in their own data, so that row is a check of the method. The tasks are laboratory perception and word memory, not school learning.

## What is a pupil's confidence rating made of? (protocol fixed first, untouched learners)

Part 8 of `PROTOCOL.md`. Ratings are cleaned of the question, then compared between different topics by the time between them. All six predictions were supported on learners not used in developing the method (`results/timescales.json`).

| Share of rating variance, % | Used classes (5,561 learners) | Untouched learners (512) |
|---|---|---|
| Question: difficulty, right or wrong, its usual rating | 17.6 | 15.7 [13.4, 18.0] |
| Trait: still shared after 90 days or more | 18.9 | **22.0 [18.5, 25.8]** |
| Drift over weeks to months | 8.0 | **7.1 [3.7, 10.6]** |
| Session (not tested, sample too small) | 2.3 | 0.0 [−3.0, 3.1] |
| Carry-over within minutes, between topics | 6.7 | **7.3 [3.9, 10.7]** |
| Everything else: this answer, topic-specific confidence, noise | 46.3 | 47.9 [43.9, 51.7] |

- The drift is not explained by measured performance: it stays at 7.1% [3.9, 10.5] once performance is removed.
- **Reading a rating** (4,528 untouched learners): subtracting a learner's usual rating makes it a *worse* sign of a correct answer (AUROC 0.691 to 0.629), because the usual rating also reflects ability. With difficulty and performance known, the rating improves the prediction (Brier −7.2 ×10⁻³ [−7.9, −6.5]), and the usual rating adds a little more (−0.5 [−0.8, −0.3]).

Limits: learners chose when to rate; the shares describe active learners with ratings spread over at least three months; "trait" means stable over the observed period; "drift" may include growing up, changing teachers or changing use of the scale.
