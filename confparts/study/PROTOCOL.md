# What are confidence ratings made of, across studies?

Written 31 December 2026, after building the method on simulated data and on the **development** labs, and before any decomposition, reliability or reading result was computed for the **confirmation** labs. Seen so far for the confirmation labs: column names, numbers of people and trials, the overall range of ratings and overall accuracy.

**Data.** Confidence Database (Rahnev et al., 2020). `study/load.py` decides which datasets are usable by rules that do not look at results: a confidence rating (not visibility or difficulty), unsigned, at least 10 people with at least 150 ratings. 108 of 180 datasets qualify. Labs (first author names) were split before the analysis: development 27 datasets from 15 labs (including Haddara, Kantner and Siedlecka, analysed earlier in Part 7 of the main protocol), confirmation 81 datasets from 44 labs. First-author names can hide shared co-authors, so labs are not perfectly independent.

**Measure.** `confparts.decompose`, distances in trials. *Evidence*: correct or not, stimulus and condition. *Stable*: covariance between a person's ratings 100 or more trials apart. *Drift*: extra covariance at 10–24 trials. *Carry-over*: extra covariance from one rating to the next. All are shares of the total variance of ratings. Averages are plain means over datasets, with intervals over labs. A dataset that the method cannot handle is reported, not replaced.

Development results: evidence 11%, stable 19%, drift 5%, carry-over 8%, remainder 57%.

| | Prediction for the confirmation labs | Supported if |
|---|---|---|
| T1 (main) | The person (stable + drift) explains more of a rating than the evidence does | 95% CI of the mean difference above 0 |
| T2 | Confidence drifts within an experiment, also after removing each person's own reaction to the conditions | 95% CI of mean drift above 0, both ways |
| T3 | A rating carries over to the next, and by more than drift | 95% CI of mean carry-over, and of carry-over minus drift, above 0 |
| T4 | In experiments, subtracting a person's usual rating makes a rating say more about the answer (it says less in the school data, −0.05) | 95% CI of the mean gain in AUROC above 0 |
| T5 | Whether subtracting helps depends on ability: the gain is smaller where confident people are also more accurate | 95% CI of the rank correlation between gain and that correlation below 0 |
| T6 | The reliability forecast is useful but optimistic: over datasets it correlates with the agreement seen between a person's first and last 25 ratings, and exceeds it by less than 0.15 on average | correlation above 0.5 and mean error between −0.15 and 0.05 |

T5 is partly expected from arithmetic: when level and accuracy go together, the level is informative. Its use is to say when to subtract. All results are reported, supported or not, and the test is run once. If a program error forces a rerun, it is described here.

## Results (added after the run)

Run once, on 81 datasets; none failed. T1 to T6 were all supported (numbers in `../README.md`, `confirmation_summary.json`). Checks added afterwards (`robust.py`) are exploratory: with each person's ratings in random order, drift is 0.0 and carry-over −0.0; without three datasets with mixed or unusual scale coding, T1 is 13.3 [7.9, 18.7]; with personal reactions to conditions counted as evidence, it is 9.9 [3.8, 15.9].
