# Does the tutor know when it is out of its depth?

A pilot study and interactive dashboard: can an adaptive tutor tell, from a learner's first few answers, when its own reading of that learner is about to go wrong?

**Status:** pilot, in progress (November 2026). Results below are complete for this setup; the "ask the learner" step is the planned next study.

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

1. **Detection.** Evidence flags unreliable learners better than the tutor's own confidence in new schools. Confidence degrades when moving schools (0.67 → 0.61); evidence does not. School by school, evidence wins in 5 of 8, so the effect is modest.
2. **Shift.** Neither score detects the school change (≈ chance), and the unreliable rate is the same in new and familiar schools. The trouble is with individual learners, not schools.
3. **Gating.** A threshold set to flag 20% of familiar learners flags 11%–46% in new schools.
4. **Acting.** Re-fitting the learner's starting knowledge from the same 5 answers makes future predictions worse on average (Brier change -3.0×10⁻³), and worst for flagged learners (-7.9×10⁻³ for evidence flags). Shrinking toward the population prior only reduces the harm (`results/shrinkage_check.json`). The tutor can notice it is reading a learner badly, but the answers it already has cannot fix that. It needs new information.

**Next study:** a tutor that, when the competence gate fires, asks the learner (self-report or a targeted diagnostic item) and uses the answer. ASSISTments has no self-reports, so this pilot does not test that step.

## Reproduce

```bash
pip install -r requirements.txt
mkdir -p data/raw
curl -L -o data/raw/as.csv https://raw.githubusercontent.com/CAHLR/pyBKT-examples/master/data/as.csv
python src/run_experiment.py   # ~2 min
python src/analyse.py
python src/shrinkage_check.py
python src/build_site.py       # writes docs/index.html
```

A clean re-run reproduces `results/summary.json`, `results/shrinkage_check.json` and `docs/index.html` exactly (checked 20 November 2026).

## Data and citation

ASSISTments 2009–2010 skill-builder data, downloaded from the pyBKT examples mirror above; the raw file is not redistributed here. If you use the data, cite:

Feng, M., Heffernan, N. T., & Koedinger, K. R. (2009). Addressing the assessment challenge with an online system that tutors as it assesses. *User Modeling and User-Adapted Interaction*, 19(3), 243–266.

## Files

- `src/bkt.py`: vectorised BKT (fit, forward filter, per-learner prior refit)
- `src/run_experiment.py`: leave-one-school-out run, writes `results/sequences.csv`
- `src/analyse.py`: metrics, bootstrap CIs, dashboard data
- `src/shrinkage_check.py`: robustness check for the re-reading action
- `src/build_site.py`: injects results into `docs/template.html` → `docs/index.html`

## Limits

BKT only (no deep knowledge tracing yet); schools are a coarse unit of shift; some misses cannot be seen from the first five answers because the learner's pattern changes later; the "ask the learner" step is untested.

Lamia Islam · PUST
