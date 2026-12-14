# How to evaluate the course experiments

Before running a comparison, write down the decision, the unit that will be new at deployment,
what is observable at that time, the primary metric and the resources available to each method.
Use the [notebook index](notebooks/00_index.md) to find the experiments. The
[review record](REVIEW.md) distinguishes code inspection from numerical reproduction.

## From a score to a decision

1. **Choose the holdout.** Start with the unit named in the question. Keep its derived
   observations together. For forecasting, use the label availability date as well as the
   issue date. Check that training inputs cannot contain held-out outcomes.
2. **Choose the comparison.** Give both methods the same evaluation cases, information
   cutoff and decision budget. Include feature selection, preprocessing, prompt selection,
   threshold choice and early stopping in the development phase. Record exceptions.
3. **Measure the difference.** Pair errors on the same cases. If a county, storm or
   photograph is the sampling unit, resample it with its observations intact. Decide
   whether each group or each observation gets the same weight. For example, recall
   pooled over tiles weights photos by their number of positive tiles. Averaging
   per-photo recalls excludes photos with no positives unless a convention is specified.
4. **Separate sources of uncertainty.** Variation across optimization seeds describes
   the fitting procedure on this dataset. A range across overlapping splits describes
   sensitivity to the split. Neither is a confidence interval for a new owner.
5. **Account for the search.** Declare one primary comparison before opening the test
   set. If several confirmatory hypotheses remain, define the family and adjust for
   multiplicity, for example with Holm's procedure. For a grid of descriptive results,
   show the full grid and label promising subgroups exploratory. A difference found
   after inspecting the test set needs new data for confirmation.

## What each exercise can establish

### Learning from observations

| Lecture | Question for the comparison | Interpretation |
|---|---|---|
| 1 | Who picked the best of the input subsets? | Split by mix design before fitting the scaler or selecting features. Choose a subset on one test half and compare its error on both halves to measure selection bias. Repeated splits can share designs. |
| 2 | Is the new case a new test, mix or design? | Related ages and formulations can straddle a row split. Report design-held-out errors for a new design. The fixed margin was matched on the same outcomes. Select it on separate designs before evaluating a decision rule. |
| 3 | Will the next bridge share an identity, county or inspection year with training? | Hold each record out once and fit the scaler within its training fold. Keep all inspections of a bridge together when testing transfer to new bridges. Exclude inspection-time fields for predictions made earlier. |
| 4 | Are the building shapes transferable across sites and years? | The evaluation changes both site and year. Separate the two shifts before assigning the error to either. Check float32 retrieval against double precision and count ties separately. |
| 5 | What can an inner validation fold influence? | Tune ridge penalties and relative lasso penalties on whole designs. Fit the scaler and calculate the lasso zeroing penalty on inner training rows only. Refit both on all outer training designs. |
| 6 | Does the screen help at the owner's inspection capacity? | Compare with rating rules at the same flagged share. The threshold minimizing realized test cost is a retrospective benchmark. |
| 7 | Do inferred regimes transfer to a different detector? | Distinguish applying the Glisan model unchanged from fitting on unlabeled Stark/Washington observations. Agreement with speed labels in the fitting period cannot establish physical onset or performance on future traffic. |
| 8 | Does tuning transfer to another site or state? | Keep sites or states intact in both loops. Break ties on inner scores in favour of the simpler setting. Separate feature attribution from the within-site thickness comparison. |

### Uncertainty and decisions

| Lecture | Question for the comparison | Interpretation |
|---|---|---|
| 9 | Was a quiet reference week available before the alarm? | Burst-window fits use the event itself. Use the earlier reference for online detection. Count hits during the burst and report false alarms and missed leaks separately. |
| 10 | Is the lower tail calibrated for strong mixes? | Count every prediction exactly once, including negative fitted means. Compare pinball loss and coverage by predicted strength. Repeated splits share training data and cannot certify a particular mix. |
| 11 | Which labels could the forecaster have seen? | Withhold the last seven issue dates at each development boundary. Rising weeks are defined by the future outcome. Use them for retrospective diagnosis. |
| 12 | Did each method spend the same number of simulations? | Random and Bayesian searches each get 15 calls. The full grid gets 16. The denser reference scan estimates the achievable gap for this simulator. Only converged fits enter the search. Check exact feasibility when predictive variance is zero. |

### Sensing and representation

| Lecture | Question for the comparison | Interpretation |
|---|---|---|
| 13 | Is a gain due to optimization or a different test population? | Compare optimizers at equal passes with separate tuning and reporting seeds. The later cycle uses observed intervals and eligible pairs. For a budget forecast, freeze the roster and schedule at the decision date. |
| 14 | Will the surrogate be used inside the training box? | Measure interpolation and extrapolation separately. Networks can share bias. Report grid coverage empirically and check the optimized setting with the simulator. |
| 15 | Is the test photograph new? | Hold out all its tiles. In the sibling experiment, average only labelled neighbours. Use the training crack rate where none are available, keeping the same test denominator. A new structure or camera requires a stronger holdout. |
| 16 | How sensitive are pixel scores and widths to the annotation and resolution? | Check duplicate scans and group adjacent tiles. Multiple hits can share a labelled pixel. Report strict overlap, tolerant overlap and calibrated widths separately. |
| 17 | How much information did the representation receive? | Compare the probes on identical photos. Separate pretraining data, local labels and inference cost. Use chronological reports when evaluating vocabulary transfer. |
| 18 | Could a new owner reproduce the screen without any labels? | Prompt selection uses 47 validation photos. The largest threshold draw uses 42 of those same photos. Count unique labelled photos across fitting, prompt choice, regularization and threshold selection. |
| 19 | Is a wrong answer a retrieval failure or a reading failure? | Exclude the citing section and resolve tied scores in document order. Score retrieval, supported answers and abstention separately. A recent pretrained model could already have seen a public test document. |
| 20 | Can a held-out flow become a training input? | A 14-day history crosses even a whole-year boundary. Count overlaps and select seeds before the test period. Treat observed target-day rain as a perfect forecast scenario. |

### Structure, physics and professional decisions

| Lecture | Question for the comparison | Interpretation |
|---|---|---|
| 21 | What changes across held-out days? | BattLeDIM's 2019 SCADA records are synthetic. Both evaluations use the same network. Compare methods on the same hidden sensors, report missing estimates and leave precision undefined when no flags are raised. Use independent utility data to assess field performance and another network to test transfer. |
| 22 | Were any held-out rooms seen during development? | Rooms 110 and 111 figured in earlier development. After thinning, 1.71% of points have a neighbour across a room boundary. Test transfer on a new scan or recompute neighbourhoods separately within each split to isolate the geometry. |
| 23 | Where is the differential equation enforced? | Compare with the reference at the same times and locations. Check the initial and boundary conditions, local errors near the front and global conservation. A first sampled crossing depends on the sampling interval. |
| 24 | Is the new storm larger or sampled differently? | Keep each storm together. Separate range extrapolation from sampling-rate changes. Compare flow integrals above base over the same time window and check late outflow separately. Include training time in runtime comparisons. |
| 25 | Who supplies the reference answer? | The tool and scorer share a simulator and tolerance. Check calculator operands at their stated precision. A successful replay establishes consistency with the tool. Independent measurement or a second solver is needed to test the tool itself. |
| 26 | Do the controllers see the same demand and information? | Pair held-out demand draws. Distinguish a retimed schedule with demand information from an online controller. Include unfinished trips in the comparison. |
| 27 | Which groups have enough positive cases to estimate recall? | Inspect counts and county-cluster intervals. Distinguish a zero rate from an undefined rate when the denominator is missing. County vulnerability cannot identify individual vulnerability. Treat small intersections as exploratory. |
| 28 | What falls inside the energy accounting boundary? | The ledger estimates board energy and caps overlapping draws. A facility estimate needs other loads and cooling. Scheduling decisions require a marginal emissions analysis. |

## Further reading

The [scikit-learn cross-validation guide](https://scikit-learn.org/stable/modules/cross_validation.html)
explains grouped and time-ordered validation. [Holm (1979)](https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf)
gives a family-wise error procedure. [NIST's percentiles guide](https://www.itl.nist.gov/div898/handbook/prc/section2/prc262.htm)
defines the median and discusses sample quantile conventions.
