# Course code and methodology review

This review covered all 28 notebook sources, their Jupyter exports, the lecture tools and
figure scripts, and public data preparation code. Execution focused on shared dependencies,
changed results and experiments that could be reproduced locally. The
[README](README.md#checking-a-change) gives the commands for subsequent checks.

Use the [methodology guide](METHODOLOGY.md) alongside the results. It identifies the
unit of evaluation, the evidence for each comparison and the limits of the conclusions
across all 28 lectures.

## Findings that affect interpretation

### Lecture 1 · Keep the mix design together

The [feature search](lectures/figures/cee_l01_framing.py) checks that each split
holds out entire designs and has at least two held-out designs to divide into halves.
Ages of a single design stay together. Comparing the winning subset's error
on the selection half with its error on the other half illustrates selection bias.
Repeated splits overlap.
The split-to-split spread measures sensitivity to the partition.

The full run reproduced the figures, diagram values and numerical results.
The independent grouped cross-validation check covers all 255 feature subsets on
the first split, with scaling learned inside each training fold.

### Lectures 2 and 3 · Check the neighbours and the held-out rows

The [concrete example](notebooks/cee_l02_nearest_neighbors.py) now subtracts coordinates
before squaring in double precision. The expanded formula could wrap for integer inputs
or lose the distance between nearby points with a large common offset. A stable sort
retains training order for exactly equal distances. Of 284 tests, eight had a tie at the
fifth neighbour within tolerance. All 276 other predictions matched scikit-learn.
Two of the eight tied predictions differed in this run, up from one. Row 326 has
training ages of 14 and 56 days around 28 on the log scale. For row 910 the encoder
maps different coarse and fine aggregate proportions to the same total.

The fixed 4.62 MPa margin was chosen to match the spread rule on the same pooled
predictions used to compare them. The observed difference in strong-mix rejection
was 2.2 percentage points. Resampling whole designs and matching the margin again
gave a central 95% range of −5.2 to +8.9 points over 400 draws. This describes variation
at fixed fits. It leaves out retraining and cannot establish equivalence of the rules.

The [bridge validation loop](lectures/figures/cee_l03_generalization.py) now checks
that each record is held out exactly once and excluded from that fold's training data.
Checking for missing predictions alone allowed repeated holdouts to overwrite earlier
predictions. The published results for all 55,155 training records were unchanged.

### Lectures 4 and 5 · Protect distances and validation folds

Lecture 4 converts load profiles to double precision before centering, normalizing or
ranking them. The exact FAISS search uses float32 and checks that every returned index
names a building. For one of 136 queries the ordering differed from NumPy within the
rounding bound. All 136 agreed up to ties. The office bootstrap compares rankings
within each draw from one campus. It cannot establish performance at a new campus.

In Lecture 5, the largest lasso penalty depended on every training design's strength,
including the outcomes used to validate each inner fold. Following the
[scikit-learn guidance on leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage),
each fold now estimates its own scaler and zeroing penalty from training designs.
The search compares fractions of that penalty by mean validation MSE. The final fit
recomputes the penalty on the outer training designs.

Across 30 splits, lasso dropped water-to-binder ratio on **11** splits (previously 12)
and produced **24** distinct dropped sets (previously 22). The first split still kept
13 of 14 features. Two searches reached the smallest tested fraction. Their results
cannot establish that least squares would give the same fit. The held-out 28-day
margin still describes repeated predictions, with multiple predictions per test.

### Lecture 7 · Check convergence before interpreting mixture components

The [EM implementation](lectures/figures/cee_l07_mixtures_bayes.py) centers log
densities before adding the log priors. It rejects empty components, zero variance
and likelihood decreases beyond roundoff. Summing the responsibilities down
contiguous columns and normalizing their totals changed the stopping point from
18 to 17 updates at Glisan and from 105 to 109 at Stark/Washington. The occupancy
crossings remained 13.7% and 15.6%. At Glisan, the largest parameter difference
from scikit-learn was about 0.000002. Model selection uses unrounded BIC values.

The Glisan threshold produced 805 errors at Stark/Washington. Fitting the local
mixture to that period's unlabeled occupancies gave 462 errors on the same period.
This comparison describes adaptation to a second detector. Use later observations
to estimate the performance of a frozen local threshold.

### Lecture 8 · Break ties inside the training folds

The [tree exercise](notebooks/cee_l08_trees_explanations.py) computes the reduction
in squared error from the two child means. Squaring integer responses could overflow
and subtracting two large sums of squares could hide a small improvement. The resulting
tree agreed with scikit-learn to within 5 × 10⁻¹⁷ on the 360 sections. For Shapley
values, mixing a fractional feature into integer background rows now retains the
fraction. The contributions explain a model prediction, without identifying a causal
effect of changing that feature.

For the state partition with seed 3, leaf sizes 80 and 160 gave identical inner
mean squared errors in the fifth outer fold. Summing trees in a fixed order lets the
simpler setting win the tie consistently. With 160 the pooled R² was −0.0448.
Substituting 80 gave −0.0380. Both are below the training-mean baseline. The
partition checks reject repeated test rows and groups that cross the holdout boundary.

### Lecture 9 · Count detections during the burst

The [simulated pressure series](lectures/build/fig/cee_l09_robust_estimation/numbers.json)
has five-minute readings. The alarm first fired five minutes after the burst began.
It stayed silent for the preceding 2,016 readings and also missed the October leak
on pipe p158. A post-repair alarm cannot count as a detection of the March event.

Huber fitting gives zero residuals unit weight and recomputes the scale at the final
coefficients using the [statsmodels convention](https://www.statsmodels.org/stable/_modules/statsmodels/robust/robust_linear_model.html).
The [RANSAC trial formula](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RANSACRegressor.html)
assumes independent draws. The exercise samples two distinct rows per trial, so
the count is approximate. Even an uncontaminated pair can have equal predictors.
A search with no usable consensus now fails explicitly.

### Lectures 10 and 12 · Define the quantity and the comparison budget

The strength example distinguishes a conditional mean, a median and a lower conditional
quantile. A fitted fifth percentile alone cannot certify a design. Evaluation needs the
loss for that quantile and an independent check of how frequently strength falls below it,
including in relevant subgroups.

The old lowest band started at zero. It missed 71 negative fitted means from 14 tests
on 11 designs. The three bands now contain 2,608, 3,724 and 1,357 predictions,
accounting for all 7,689 held-out predictions. Negative predictions remain visible
as extrapolation errors. Below 30 MPa the residual SD is 6.0 MPa. The share of
measurements below the fitted lower limit changes as follows.

| Method | Previous share | Corrected share | 95% design bootstrap interval |
|---|---:|---:|---:|
| Constant training quantile | 12.9% | 15.3% | 11.6–19.3% |
| Mean minus 1.645 residual SDs | 2.9% | 2.8% | 1.2–4.7% |
| Quantile regression | 7.6% | 7.4% | 4.6–10.4% |

The bootstrap resamples designs with their predictions held fixed. It measures
sensitivity to the evaluated designs. It omits the variation from refitting the
models. The overall and high-strength results, including the 13.5% used in
Lecture 11, are unchanged.

For valve selection, random and Bayesian search each spend 15 simulations. The full grid
uses 16. Label the grid separately when comparing efficiency. A scan with no feasible
settings now fails explicitly. An optimum at the edge calls for a wider search. The
shared simulator checks report times against the requested duration before a daily
minimum or a mass balance can be computed.

The Gaussian process now discards failed or nonfinite optimizer results. At zero
predictive variance a pressure equal to the service threshold is feasible. The
expected improvement is the positive part of the gain. A small positive variance
would assign only a 50% chance of feasibility at that threshold.

### Lecture 11 · Forecasts must use information available at issue time

The original fit included seven outcomes in January 1970. Calibration included seven
outcomes in January 1980. Both stages therefore used information unavailable at the first
forecast of the next period. The [forecast code](lectures/figures/cee_l11_conformal_shift.py)
and [notebook](notebooks/cee_l11_conformal_shift.py) now enforce the seven-day horizon
on a daily calendar. The last training and calibration targets are 31 December 1969 and
31 December 1979. Dropping those forecast rows leaves the observations available for lags.

| Quantity | Previous | Corrected |
|---|---:|---:|
| Training rows | 7,305 | 7,298 |
| Calibration rows | 3,652 | 3,645 |
| Test forecasts, 2000–2025 | 9,490 | 9,490 |
| Fixed interval coverage | 87.9% | 88.0% |
| Fixed coverage when flow rises more than a factor of e | 28.1% | 28.5% |
| Adaptive coverage | 89.8% | 89.8% |

The [published numbers](lectures/build/fig/cee_l11_conformal_shift/numbers.json) and
[slides](lectures/build/cee_l11_conformal_shift.pdf) reflect the rerun. The result key
`exchangeable` is now `random_splits`. Those splits describe sensitivity to grouping.
They cannot establish exchangeability of future river flows. A rise is defined using
the realized outcome, so the 28.5% is a retrospective diagnostic. To evaluate a warning
rule, define the subgroup using inputs available on the issue date, then score it in
later years.

The rank calculation now handles exact decimal boundaries. Ties can increase coverage.
The notes distinguish marginal coverage under exchangeability from the observed coverage
under delayed feedback. See [Angelopoulos and Bates](https://arxiv.org/abs/2107.07511)
and [Gibbs and Candès](https://arxiv.org/abs/2106.00170). The weighted conformal example
includes the new point's mass at infinity, as specified in
[Tibshirani et al., Corollary 1](https://arxiv.org/pdf/1904.06019#page=4).

### Lecture 13 · Separate inspection timing from optimization

The [bridge pairs](scripts/derive_nbi_us.py) use the actual gap between inspections
and require an eligible later record. A budget prepared in 2022 would have required
a roster and planned dates available then. The later cycle is a retrospective
comparison of optimizers on the same pairs.

Holding Newton's fitted weights and the 17,746 eligible Illinois pairs fixed,
the [interval check](notebooks/cee_l13_stochastic_gradient.py) gives 2,688 expected
drops at the recorded intervals and 2,160 at a common 24 months. Against 2,359
observed drops the error changes sign. The observed outcomes came from the original
schedule. They cannot tell us how rescheduling would affect deterioration or whether
the shift in national drop rates accounts for the miss.

The original figures and scores reproduced. On small datasets a pass can end
before the PyTorch check finishes. Both implementations now reshuffle at each
new pass. Distinct checkpoints that share an update each receive a copy of the
weights. The regression tests cover a partial last batch and reject label columns
that could broadcast against the fitted probabilities.

### Lecture 14 · Check repeated gradients and interpret coverage on the grid

A second backward pass previously accumulated gradients from the first. The exercise
now clears every reachable gradient before propagating through shared parents.
The full notebook agreed with PyTorch within 5.6 × 10⁻¹⁷ on the gradient check.
Lectures 11 and 14 use the same decimal calculation for the conformal rank.

The one-sided pressure margin covered **96.2%** of the fixed map. The usual
[conformal coverage result](https://arxiv.org/abs/2202.13415) assumes exchangeability.
The Sobol calibration settings and fixed grid do not satisfy that assumption, and
optimization selects a particular setting. Simulator checks found four shortfalls
among 12 network picks before the margin and zero after it. These are empirical
results for the simulator.

### Lecture 15 · Keep held-out labels out of neighbouring-tile predictions

The [sibling comparison](lectures/build/cee_l15_convolutional_networks.pdf#page=21)
originally displayed ROC AUC 0.86 using labels from all surrounding tiles.
A held tile could supply the label used to predict another held tile. Restricting votes to
the 5,628 labelled siblings gives **0.802** on the same 5,580 held tiles. For the
62 tiles without a labelled neighbour, the score is the training crack rate (15.26%).
An independent grid calculation reproduced both values (0.86147 and 0.80195).
A regression test flips the held labels and checks that every prediction stays the same.

This diagnostic asks how useful local labels are when they are available. For a new
photograph they are unavailable. The frozen probe gained 0.018 average precision
beyond the median gain from adding the same number of other tiles. The estimate is
conditional on this split and its three control draws. Evaluate new structures with
structure-level holdouts if identifiers become available.

### Lectures 15, 17 and 18 · Count every label used for selection

The [vision experiment](lectures/figures/cee_l18_vision_foundation.py) picks a prompt using
47 labelled validation photos. Even the fixed 0.5 cutoff uses that prompt. The small-sample
probes also borrow a regularization strength from the full comparison. The
[revised slides](lectures/build/cee_l18_vision_foundation.pdf) identify those choices.
For a study of a new owner with no labels, freeze the prompt, cutoff and regularization
before seeing local labels. For a study of a limited labelling budget, include tuning
photos in that budget. Reserve a separate owner or site for the final evaluation.

The Lecture 18 draw uses up to k validation photos per surface. With 16 training
photos per surface, each of the ten validation draws used all 11 deck and 15 wall
photos and 16 of 21 pavement photos. That gives **42 validation photos**, in
addition to the 48 training photos. Those 42 are a subset of the 47 used for
prompt selection. The smaller draws have k photos per surface in both sets.
The validation tile counts matched all 50 published draws.

All 56,092 feature rows were checked against the tile index. All tiles from a photograph
stay together in the standard split, with 137 training, 47 validation and 46 test photos.
The three probes matched the published metrics with default CPU settings. Running
on one thread moved ResNet average precision by 0.00000164 overall and 0.00000416 on pavement. The affected notebooks allow
0.00001 on that metric while keeping the other checks. Ten draws on the same test photos
describe variation in label choice. For uncertainty across photos, resample whole photos.

The shared score function reports recall and review share at the chosen threshold.
Accuracy always uses 0.5. Scores and labels must be aligned vectors. Otherwise a
column of probabilities can be compared against every label by NumPy broadcasting.

### Lecture 16 · Distinguish local agreement from width accuracy

Shifting the [crack masks](lectures/build/fig/cee_l16_segmentation/numbers.json)
by two pixels lowered strict IoU from 1 to 0.38. F1 within two pixels still rounded
to 1. Several predicted pixels can match one labelled pixel. A high tolerant score
can therefore coexist with an incorrect width. Scores now require aligned boolean
masks, and an empty reference mask supplies no nearby matches.

Adding the smoothed Dice term changed test F1 by −0.004. For cross-entropy alone
minus the combined loss, the paired 95% interval ran from −0.006 to +0.016.
Resampling images measures uncertainty for one fitted pair of networks. The
interval includes zero and leaves uncertainty from retraining unmeasured.

### Lectures 17 and 19 · Check each report and each retrieval candidate

A batch can contain the expected total number of masks while an individual report
has two and another has none. Lecture 17 now checks each report after tokenization.
All 1,102 masked predictions were rescored on CPU and the summary matched. The
image shuffle requires each block exactly once. The original images must reproduce
the cached features before a shuffled result is interpreted.

For [Lecture 19](lectures/figures/cee_l19_language_models.py), section recall excludes
the citing section and resolves tied scores in document order. Counting only strictly
higher scores could credit more than k sections in the top k. On all 221 cross-references,
neither TF-IDF nor BGE had a tie at the cited section. Both methods reproduced
the published recall curves for k from 1 to 20. This check uses the manual's own
references. It does not estimate answer quality for questions written by students.

### Lecture 20 · Keep test outcomes out of training histories

The [split experiment](lectures/build/fig/cee_l20_time_series/numbers.json) counts
distinct test dates whose measured flow appears in a training input. With the selected
14-day history, even assigning whole water years at random allowed overlap.

| Assignment | Test dates whose flow appeared in training inputs |
|---|---:|
| Random days | 2,190–2,191 |
| Random water years | 28–84 |
| Later water years | 0 |

These counts apply to models that use past flow. The chronological comparison better
represents a future forecast. Every model must supply a finite prediction on each
observed day. Previously, a missing prediction could count as a negative alert.

The network and windowed models now widen unsigned day indices before subtracting
lags. Training rejects overlapping periods and stops before optimization if there
are no usable windows. The cache distinguishes all training dates, including sets
of equal length with the same start date. The scoring code rejects predictions that
would lose precision in conversion to double and checks each Chronos quantile.

Of 2,191 observed test days, 10 exceeded the training threshold. Persistence and the
forest each caught four. They produced six and one false alarms respectively. Several
days may belong to the same storm. Compare paired errors over more storms before
ranking models. The LSTM example selects a representative run by median test NSE.
For an operational trial, preselect the run or ensemble and use archived rainfall
forecasts available at the time of issue.

### Lecture 21 · Keep the sensor denominator visible

The [BattLeDIM study](https://repository.tudelft.nl/file/File_35d44550-ff13-4460-a987-55262db2a557#page=6)
describes a virtual test bed that generated the 2018 and 2019 SCADA series. Lecture 21
previously called these field readings. The exercise compares simulations under
different conditions on the same network. Field performance remains untested.
The published `loo.real` key and `real.png` filename are retained for compatibility.

The training mean raises no low-pressure flags on the test days. Precision is
undefined, recorded as `null`, and recall is zero. When sensors are hidden one at a
time, the nearest-in-zone method can estimate 32 of 33 sensors. The notebook compares
medians on those same 32 and identifies the omitted sensor. A nonfinite model result
now fails evaluation instead of shrinking the denominator.

Each learning rate starts from the same seeded weights. The short CPU exercise stops
after at most eight epochs and three rates. Its rankings can differ from those of the
full training run. The notebook reports the current scores and labels conclusions
that depend on the full budget.

### Lecture 22 · Check whether the matches determine a rigid motion

Three noncollinear pairs can determine a proper rotation even when all the points lie
on a plane. A line leaves one rotation undetermined. The registration code now rejects
degenerate matches and records no pose when the distance cap eliminates all pairs.
On 5,000 synthetic points, the known-motion check recovered the target with RMS error
below 3 × 10⁻¹⁵. A real scan still needs an independent alignment check.

The covariance features are computed before splitting rooms. A comparison of
the 24 nearest neighbours for each of the 1,577,190 points after voxel selection
found identical distances and indices with the revised search. For 26,919 points
(1.71%), at least one neighbour belongs to another room. This shares geometry
across the split. The training columns still exclude the held-out labels.
The comparison asks how well these models label other rooms in the same scan.

To audit this count on CPU, run the following from the repository root with the
course environment active and the Lecture 22 sample prepared. Each query uses
the same 24 entries as the covariance features, including the query point.

```bash
PYTHONPATH=lectures/figures python - <<'PYTHON'
import numpy as np

import cee_l22_point_clouds as clouds
import craslab

scan = clouds.prepare(craslab.load_sample(), clouds.VOXEL)
tree = clouds.point_index(scan.xyz)
crossing = 0
for start in range(0, len(scan.xyz), 100_000):
    rows = slice(start, start + 100_000)
    _, nearest = tree.query(scan.xyz[rows], k=clouds.K_EIG)
    mixed = scan.room[nearest] != scan.room[rows, None]
    crossing += np.count_nonzero(mixed.any(axis=1))
print(crossing, len(scan.xyz), crossing / len(scan.xyz))
PYTHON
```

PointNet fills the final set in each column by sampling points from
that column. A point can therefore receive two predictions with different global
features. The code explicitly keeps its final prediction and scores it once.
A small CPU fold reproduced the previous predictions, sparse confusion counts,
training losses and split sizes for all methods.

### Lecture 23 · Check initial conditions and output times

The truncated consolidation series has a small residual at time zero. The
[reference solution](lectures/figures/cee_l23_physics_informed.py) imposes the
initial profile exactly and uses the semi-infinite diffusion solution below a
time factor of 0.0001. The tests integrate the pressure profile across depth
on both sides of that threshold and invert the average degree of consolidation.

The [Ogata–Banks solution](https://pubs.usgs.gov/pp/0411a/report.pdf#page=6)
supplies the downstream boundary for the transport comparison. This tests the
interior discretization with a known boundary. Output times must map uniquely
to ordered grid steps. A first sampled threshold hit depends on the sampling
interval, even when the concentration field is exact.

The full 83-network run reproduced the published scores apart from timings.
It exposed an overflow in an unused branch of the analytical solution at
time zero. After correcting that branch, the reference calculations matched
all ten sampled arrival times with overflow trapping enabled. The initial
condition changed two plots and their summary image.

### Lecture 24 · Integrate the flood over elapsed time

The [water balance](lectures/figures/cee_l24_learning_dynamics.py) integrates
discharge above base. The 73 hourly samples span 72 intervals. Trapezoidal
integration gives each endpoint half weight. The mean offset is the volume
difference divided by 259,200 seconds. Integer inflow arrays now produce
floating-point discharges throughout routing.

Across 500 test floods and three seeds the maximum ratio to inflow still
rounds to 107.0%. The excess on that flood changed from 68,011 to 67,621 m³.
The largest ratio to the solver changed from 1.085 to 1.084. Extending the
first 50 storms by 200 hours, at most 1.23% of the extended inflow exited
after hour 72. This denominator includes the return to base flow. A short
window alone cannot establish how much water the solver loses.

All scores outside the volume calculations matched the published results.
The tables retain the original timing measurements. The reduced notebook ran
through the same solver check. The full water-balance assertions also passed
against the three regenerated network results.

### Lecture 25 · Separate replay from model performance

A fractional hour can round to an integer when converted to binary floating
point. The harness now checks the decimal input first. Calculator evidence uses
the last digit as written, including its exponent. The script and notebook both
replayed 548 conversations containing 1,892 replies. Every recorded tally matched.
This checks the harness against those transcripts. The scorer and tools still
share a simulator, so independent validation would require another reference.

### Lecture 27 · Check denominators before interpreting a disparity

A group with no positive cases has undefined recall. A group without negative
cases has undefined false-alarm rate. When no bridge is flagged, precision is
undefined. The report distinguishes each of these cases from a measured zero.
The county bootstrap omits undefined draws and rejects a rate interval when at
least 2.5% of draws lack its denominator. This is a reporting rule for this
exercise. For small groups, inspect the underlying counts and missing draws.

Thresholds use attainable validation rates. For example, seven catches among
100 positives meet a target of 7%. Rounding a floating-point product up could
require eight. The strict threshold now includes all ties at the selected score.

### Lectures 16–22, 25 and 28 · Reproduce the energy estimate after checkout

The energy ledger previously used the modification time of each result file. A checkout
could make independent runs appear simultaneous. The eight producers now record their end
times. For the existing records, original file times and durations were checked against
the previously published run windows before migration. These are reconstructed historical
times. [Lecture 28](lectures/figures/cee_l28_ai_infrastructure.py) reproduced all
195 checked values. Its estimate covers the GPU board, with overlapping draws capped at
the board limit. A facility energy estimate would require additional measurements.

## Maintenance and verification

- The six extracted Python derivations keep the existing shell commands. Illinois bridges,
  pavement, electricity, discharge and traffic outputs matched byte for byte. All 1,299,045
  national bridge transitions matched after decompression. All 671 CAMELS basins matched
  the existing flow and weather arrays. The checks also covered 39,856 crack branches
  and a sample of 50,000 raw point-cloud records.
- Regression tests cover numerical overflow, invalid narrowing, missing dates, split
  leakage, delayed feedback, cache order, metrics and publication failures. An invalid
  figure run, a malformed notebook export and an empty PDF export each preserved the
  previous output. The fraction renderer now preserves compound denominators.
- Removed the unused `SNOW`, `ROOM_NAMES` and `ruler` definitions and consolidated the
  duplicated ViT reader and feature writers. Keep the independent teaching examples in
  the notebooks so exported cells remain runnable. Compare them with the shared functions
  when a formula changes. Retain the intentionally unstable inverse in Lecture 5.
- The review used the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html),
  [Google Shell Style Guide](https://google.github.io/styleguide/shellguide.html),
  [PEP 8](https://peps.python.org/pep-0008/) and [PEP 257](https://peps.python.org/pep-0257/).
  The existing Ruff configuration retains 100 columns and exceptions for reactive
  notebook cells and mathematical notation. Ruff and its formatting check passed on
  121 Python files. ShellCheck and Bash syntax checks passed on all 18 shell scripts.

### Reproduction coverage

| Lectures | Verification |
|---|---|
| 1–15, 23, 24, 26–28 | The original 20 full runs matched the results published at that time, excluding timings. After correcting Lecture 15, the sibling experiment, probes, resolution test and gradient examples were repeated. Full training from scratch predates the correction. |
| 16–19 | Checked 484 image geotransforms, synthetic masks, cached vision probes, sampled embeddings, report eligibility and the selected prefix. The complete CLIP checkpoint was unavailable offline. Synthetic embeddings were used to check the prompt and sampling code. |
| 20 | The river and bridge stages matched, including alert counts for persistence and both forest scenarios. Chronos-2 returned three finite CPU forecasts. |
| 21, 22, 25 | Checked the 2,017-step hydraulic week, 135 building meshes, point registration, agent tool outputs and the peak mass imbalance. The reduced Lecture 25 replay reproduced 1,130 checked values. |

The latest CPU runs of Lectures 12 and 27 reproduced the published figures
and non-timing results. Lecture 27's notebook matched 906 recorded values.
An independent grouping of the Lecture 10 predictions confirmed the revised
counts and rates. Both the PowerPoint and the tagged PDF were rebuilt. A
page-by-page comparison of the PDFs found changes on pages 4, 14 and 24.
Visual checks confirmed the revised table, chart and recap. The other 22
rendered pages matched exactly. The exported notebooks for Lectures 10, 12
and 27 completed on CPU.

The reduced Lecture 22 notebook completed on CPU. The three networks
ran for two epochs on the split holding out room 110. The notebook
also checked the five-room height baseline, the known motion, all seven
starting angles, 135 model elements and the wall classifications. This
run exercises the training code. Reproducing the published neural scores
would require the full 100 epochs in each of five folds.

Lecture 25 also ran live on CPU with the two pinned Qwen3.5 models in
float32. On the same ten questions, the 0.8B model escalated all ten. The
2B model returned seven correct reports and escalated three. Comparing
only reports would hide the difference in how many questions each model
answered. The small sample and different inference precision limit comparisons
with the full runs.

The preceding pass reran the figure scripts for Lectures 1, 13, 23 and 24 on CPU.
Lecture 13's additional interval scenario was checked separately in the notebook
and script. The revised decks for Lectures 13, 23 and 24 contain 82 pages. Comparing
rendered pages against the previous versions located eight changed pages. All
eight were inspected. The Jupyter runs covered Lectures 1 and 13 and the reduced
settings of Lectures 23 and 24. The new interval check and the full water-balance
table were also verified separately.

Earlier reruns of Lectures 1, 3 and 5 matched the results then published with
default thread settings. Both concrete comparisons in Lecture 17 also matched.
For Lecture 2 only the neighbour verification changed. For Lecture 7 the update counts,
unrounded likelihoods and trace densities changed. The classification results held.
The revised slides for Lectures 2, 3, 5, 7, 8, 9, 14, 16 and 21 were rebuilt in PowerPoint
and PDF. Rendering all 93 pages of Lectures 8, 9 and 16 at 720 pixels changed only
the three revised teaching slides. Lecture 16 changed speaker notes and alternative
text, so its original PDF was retained.
Lecture 4 reproduced its published numbers and Lecture 5 changed
the lasso results above. Lecture 14 reproduced all reported values apart from timings.
The Lecture 4 clustering illustration differed in a small patch with one thread.
Its default-thread rendering matched the original PNG byte for byte.

In an earlier check, a single-thread Lecture 3 run
changed 47 values tied to neighbour ordering. The curves moved by up to 0.0007 and
the selected values of k stayed the same. Record thread settings with future runs.

The full CPU runs for Lectures 8 and 9 matched all 27 published PNG, JSON and
TeX files byte for byte. The Lecture 8 control used the earlier code with the
same single-worker forest setting. For Lecture 16, all nine result groups
computed before training matched. The Lecture 20 CPU checks
covered both LSTM forecasting scenarios and a CNN simulation for ten optimizer
steps each. The trained LSTM recurrence agreed with PyTorch within 2 × 10⁻¹⁶.
Chronos also returned ordered 5th, 50th and 95th percentiles for three days.

This host had no usable CUDA device. The full reference experiments for Lectures 16–22
and 25 and GPU power measurements remain unverified. CPU attempts included partial
training. Lecture 17 now loads tiles in the main process on CPU after a tensor transfer
failure with worker processes. With the datasets, checkpoints and reference
hardware available, `make -C lectures verify-gpu` runs the eight comparisons
serially and keeps their outputs separate from the published files.

For Lecture 18, the SAM check recovered 197 eligible cracks and 750 building
candidates. The previous and revised code gave identical masks and quality scores
on the example crack. Its CPU intersection over union was 0.09857, compared with
0.09848 on the reference GPU.

For Lecture 19, GPT-2 reproduced the top five tokens and greedy continuation for
the selected prefix. The largest change in its top-five probabilities compared with
the GPU reference was 0.0000022. Two sample reports gave the same summed loss
separately and in a batch. Cached Qwen prompts and independently read prompts agreed on the
event codes in a small CPU check. Replaying the saved 22 answer pairs reproduced
both scoring rules. This replay checked the scoring code without regenerating the
full set of answers. Across Lectures 15, 17, 18 and 19, 23 regenerated PNG figures
matched their previous files byte for byte.

### Publication and student setup

- All 28 marimo sources passed static checks. The course checker validated the Jupyter
  files and compared the cells with fresh exports. This check does not execute every
  notebook. Lectures 2, 3 and 7 completed on CPU both as marimo scripts and by executing
  the exported Jupyter code cells sequentially. Lecture 12 and the reduced Lecture 17
  notebook also completed on CPU. All exported code cells for Lectures 4, 5, 8, 9 and 14
  completed on CPU. For Lectures 16 and 20, the cells through the training definitions
  ran with small CPU training examples. A two-pass U-Net check selected the lowest
  threshold. A 22-pass check on larger crops selected 0.50. Both checked execution
  only. Lecture 21 completed on the reduced CPU setting.
  Its 318 training-independent entries agreed with the published results, including
  all 287 numeric values exactly. All four reduced searches ended at a boundary.
  The reduced fits check the workflow and cannot reproduce the full-budget scores.
  Selected Lecture 15 Jupyter cells reproduced the corrected sibling comparison,
  convolution checks, activation maps and resolution results.
  The shared metric cells for Lectures 15, 17 and 18 were also checked against the
  Python implementation with valid, non-finite, complex and misaligned inputs.
- The numerical scan originally flagged 428 mentions. After the corrections,
  [156 source notes](lectures/number_sources.tsv) account for 420 remaining mentions
  without direct matches in each deck's own results. The register distinguishes
  estimates, examples, settings, identifiers, derived results, other lectures and
  external sources. The raw scan still exits nonzero. The automated comparison
  detects changes to the registered tokens. It cannot verify the surrounding claims
  or independently certify an external estimate. Four Lecture 10 mentions now
  coincide with unrelated rounded interval endpoints. Their independent derivations
  remain important. The two fitted limits differ by 28.88 − 27.70 ≈ 1.2 MPa,
  the ratio of pinball slopes is 0.95 / 0.05 = 19 in two places, and 34 / 746
  rounds to 4.6% strictly below the fitted quantile.
- All 209 regression tests passed in a clean Git archive. The earlier clean build preserved the
  SHA-256 hashes of all 85 tracked publication files. The published equation text also
  matched across 335 PowerPoint equations after changes to the fallback renderer.
- A fresh Pixi environment used cached packages and the documented Linux CPU setup.
  The selective installation omitted the SUMO packages. The full environment was
  supplemented from local wheels reconstructed from installed files and checked
  against their recorded hashes. A clean network installation and the hosted
  [CI workflow](.github/workflows/course.yml) still need independent confirmation.

### Static typing

Pyright 1.1.414 reported **zero errors and zero warnings** across 67 tracked
Python files in the figure, preparation and publication directories. This closes
the previous 52 diagnostics in Lectures 10, 12, 22, 25 and 27. Lectures 19 and
25 now share a decoder module. The [instructions](README.md#static-typing)
pin pandas stubs to 3.0.5.260730. Notebook checks run separately.

Eight line-level exceptions remain for library annotations. No diagnostic
category is disabled across the project.

- Matplotlib accepts a fractional
  [3D zoom](https://matplotlib.org/stable/api/_as_gen/mpl_toolkits.mplot3d.axes3d.Axes3D.set_box_aspect.html),
  continuous marker heights, arrays of heights and fractional
  [marker sizes](https://matplotlib.org/stable/api/_as_gen/mpl_toolkits.mplot3d.axes3d.Axes3D.scatter.html).
- Scikit-learn accepts one length scale per input in its
  [Matérn kernel](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.Matern.html)
  and a boolean for
  [early stopping](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html).
- The [Latin hypercube](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.LatinHypercube.html)
  and [Sobol](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.Sobol.html)
  samplers retain SciPy's legacy seed argument. Passing the same integer as
  `rng` changes the initial settings. Compare the generated designs before
  updating SciPy or migrating the arguments.
