# Course code and methodology review

This review covered all 28 notebook sources, their Jupyter exports, the lecture tools and
figure scripts, and public data preparation code. Execution focused on shared dependencies,
changed results and experiments that could be reproduced locally. The
[README](README.md#checking-a-change) gives the commands for subsequent checks.

Use the [methodology guide](METHODOLOGY.md) alongside the results. It identifies the
unit of evaluation, the evidence for each comparison and the limits of the conclusions
across all 28 lectures.

## Findings that affect interpretation

### Lectures 10 and 12 · Define the quantity and the comparison budget

The strength example distinguishes a conditional mean, a median and a lower conditional
quantile. A fitted fifth percentile alone cannot certify a design. Evaluation needs the
loss for that quantile and an independent check of how frequently strength falls below it,
including in relevant subgroups.

For valve selection, random and Bayesian search each spend 15 simulations. The full grid
uses 16. Label the grid separately when comparing efficiency. A scan with no feasible
settings now fails explicitly. An optimum at the edge calls for a wider search. The
shared simulator checks report times against the requested duration before a daily
minimum or a mass balance can be computed.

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

### Lectures 15, 17 and 18 · Count every label used for selection

The [vision experiment](lectures/figures/cee_l18_vision_foundation.py) picks a prompt using
47 labelled validation photos. Even the fixed 0.5 cutoff uses that prompt. The small-sample
probes also borrow a regularization strength from the full comparison. The
[revised slides](lectures/build/cee_l18_vision_foundation.pdf) identify those choices.
For a study of a new owner with no labels, freeze the prompt, cutoff and regularization
before seeing local labels. For a study of a limited labelling budget, include tuning
photos in that budget. Reserve a separate owner or site for the final evaluation.

All 56,092 feature rows were checked against the tile index. All tiles from a photograph
stay together, with 137 training, 47 validation and 46 test photos. The three probes
matched the published metrics with default CPU settings. One thread moved ResNet average
precision by 0.00000164 overall and 0.00000416 on pavement. The affected notebooks allow
0.00001 on that metric while keeping the other checks. Ten draws on the same test photos
describe variation in label choice. For uncertainty across photos, resample whole photos.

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

Of 2,191 observed test days, 10 exceeded the training threshold. Persistence and the
forest each caught four. They produced six and one false alarms respectively. Several
days may belong to the same storm. Compare paired errors over more storms before
ranking models. The LSTM example selects a representative run by median test NSE.
For an operational trial, preselect the run or ensemble and use archived rainfall
forecasts available at the time of issue.

### Lecture 22 · Check whether the matches determine a rigid motion

Three noncollinear pairs can determine a proper rotation even when all the points lie
on a plane. A line leaves one rotation undetermined. The registration code now rejects
degenerate matches and records no pose when the distance cap eliminates all pairs.
On 5,000 synthetic points, the known-motion check recovered the target with RMS error
below 3 × 10⁻¹⁵. A real scan still needs an independent alignment check.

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
  103 Python files. ShellCheck and Bash syntax checks passed on all 18 shell scripts.

### Reproduction coverage

| Lectures | Verification |
|---|---|
| 1–15, 23, 24, 26–28 | All 20 figure runs matched the published results under the numerical comparison rules, excluding run timings. This includes nested cross-validation in Lecture 8 and CPU training in Lecture 15. |
| 16–19 | Checked 484 image geotransforms, synthetic masks, cached vision probes, sampled embeddings, report eligibility and the selected prefix. The complete CLIP checkpoint was unavailable offline. |
| 20 | The river and bridge stages matched, including alert counts for persistence and both forest scenarios. Chronos-2 returned three finite CPU forecasts. |
| 21, 22, 25 | Checked the 2,017-step hydraulic week, 135 building meshes, point registration, agent tool outputs and the peak mass imbalance. The reduced Lecture 25 replay reproduced 1,130 checked values. |

Lectures 3 and 5 matched with default thread settings. A single-thread Lecture 3 run
changed 47 values tied to neighbour ordering. The curves moved by up to 0.0007 and
the selected values of k stayed the same. Record thread settings with future runs.

This host had no usable CUDA device. The full reference experiments for Lectures 16–22
and 25 and GPU power measurements remain unverified. CPU attempts included partial
training and a worker failure during tensor transfer. With the datasets, checkpoints and
reference hardware available, `make -C lectures verify-gpu` runs the eight comparisons
serially and keeps their outputs separate from the published files.

### Publication and student setup

- All 28 marimo sources passed static checks. The course checker validated the Jupyter
  files and compared the cells with fresh exports. This check does not execute every
  notebook. The revised Lecture 12 notebook also completed on CPU.
- The numerical scan originally flagged 428 mentions. After the corrections,
  [159 source notes](lectures/number_sources.tsv) account for 427 remaining mentions
  without direct matches in each deck's own results. The register distinguishes
  estimates, examples, settings, identifiers, derived results, other lectures and
  external sources. The raw scan still exits nonzero. The automated comparison
  detects changes to the registered tokens. It cannot verify the surrounding claims
  or independently certify an external estimate.
- The 69 regression tests passed in an isolated checkout. Cleaning preserved the
  SHA-256 hashes of all 85 tracked publication files. The published equation text also
  matched across 335 PowerPoint equations after changes to the fallback renderer.
- A fresh Pixi environment used cached packages and the documented Linux CPU setup.
  The selective installation omitted the SUMO packages. The full environment was
  supplemented from local wheels reconstructed from installed files and checked
  against their recorded hashes. A clean network installation and the hosted
  [CI workflow](.github/workflows/course.yml) still need independent confirmation.

### Static typing

Pyright 1.1.414 reported **760 diagnostics across 24 lecture figure scripts** in a
pass over 66 tracked files. The 23 preparation and publication tools, all 15 shared
figure modules and the scripts for Lectures 6, 11, 26 and 28 were clear. The previous
pass reported 2,503 diagnostics. The two totals reflect changes in the code, the
import paths and the availability of pandas type information. Their difference is
not a count of runtime bugs fixed.

The [reproduction instructions](README.md#static-typing) pin the pandas stubs to
3.0.5.260730. Both the working tree and an isolated checkout gave the same result.
There is one local Pyright exception for Matplotlib's fractional
[3D zoom](https://matplotlib.org/stable/api/_as_gen/mpl_toolkits.mplot3d.axes3d.Axes3D.set_box_aspect.html),
which has a regression test. No diagnostic category is disabled in the project.

The largest remaining groups are Lectures 17 (72), 15 (68) and 19 (67). Check
whether an optional model output can be absent before accessing it. Then give the
remaining nested experiment results explicit types and verify the plots against
the saved results. Keep the full type check visible when changing these scripts.
