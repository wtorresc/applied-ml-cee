# Course code and methodology review

This review covered all 28 notebook sources, their Jupyter exports, the lecture tools and
figure scripts, and public data preparation code. Execution focused on shared dependencies,
changed results and experiments that could be reproduced locally. The
[README](README.md#checking-a-change) gives the commands for subsequent checks.

## Findings that affect interpretation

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
  notebook cells and mathematical notation. Ruff and formatting passed on 94 Python files.
  ShellCheck and Bash syntax checks passed on all 18 shell scripts.

## Remaining checks in priority order

1. **Reproduce the remaining expensive experiments on the reference hardware.**
   Figure runs matched the stored results for Lectures 1, 2, 4, 5, 6, 7, 10, 11, 27
   and 28 with timing fields excluded. A single-thread run of Lecture 3 differed in
   47 values tied to nearest-neighbour ordering, with curve changes up to 0.0007 and
   unchanged choices of k. Record thread settings with future runs. Lecture 5 also
   changed on one thread and matched under the default settings. Lecture 8's nested
   cross-validation and the full GPU experiments were not completed.
2. **Review numeric claims in context.** The command `make -C lectures numbers` flagged
   428 numerical mentions without direct matches in the corresponding results. These
   include worked examples, previous lectures and external statistics. Check each
   against its source before changing it. All 28 marimo notebooks passed static checks
   and all 28 Jupyter files passed schema and compilation checks. Lectures 11 and 28
   ran on CPU. Lecture 25 reproduced 1,130 checked values in reduced mode. The cached
   vision sections of Lectures 15, 17 and 18 ran successfully. The uncached CLIP
   checkpoint prevented the rest of Lecture 18 from running offline.
3. **Continue static typing incrementally.** Pyright 1.1.414 reported 2,503 diagnostics,
   down from 2,528 in the original non-notebook code. The final pass included the six
   new derivations. Many findings concern pandas return types, model APIs and nested
   result dictionaries. Prioritize the forecast and classification modules. Give
   structured results explicit types and validate incoming columns at the reader.
   Avoid blanket suppressions. Passing runtime tests do not resolve these diagnostics.
