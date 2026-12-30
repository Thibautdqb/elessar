# Scientific contract for the 1.2 candidate

Statistical results are conditional on a sampling model. Executable regression checks, simulation
calibration and reference comparisons support the documented domains; passing them does not prove
universal validity. This contract distinguishes numerical definitions, approximations and unavailable
inference. It does not certify provenance, stationarity or independence from the observed table alone.

| Output | Meaning and conditions | Guard or limitation |
|---|---|---|
| Counts, quantiles, moments, entropy | Descriptions of the observed finite values, subject to float64 precision | Moments use centred magnitude scaling; unrepresentable variance/range/sums are identified. A description is not a population guarantee. |
| Median interval | Exact conservative order-statistic interval for an IID population median | Exact binomial ranks replace the normal approximation. No finite interval is claimed when the requested coverage cannot be attained. Ties can make it conservative. |
| Mean interval, Wilson proportion interval | IID sampling; Student mean interval additionally needs normality or a suitable large-sample approximation | These do not become serially calibrated merely because a date column is present. The numeric profile exposes its IID condition. |
| IID Pearson/Spearman/Kendall | Tests of the prescribed association under their distribution and exchangeability assumptions | Pearson's t reference is exact under bivariate normality; Spearman's t p-value and Fisher intervals are approximations, especially at small sizes. Automatic shape selection is not a distributional certificate. |
| IID categorical/mixed tests | Bias-corrected V with a chi-square approximation; eta with Kruskal-Wallis; binary AUC with Mann-Whitney | Sparse expected cells, small groups and ties affect approximations. Rejection gives evidence of association, not causality. |
| Serial Kendall/categorical/mixed tests | Conservative symmetric truncated time-shift (TTS), on original levels in a fixed central window | Process-independence null; at least one process must be strictly stationary, and statistic/type policy fixed. Irregular/missing/unbalanced inputs are unavailable, without IID fallback. Balanced panels shift entity vectors together. |
| Serial numeric target | TTS of a prescribed maximum of absolute Spearman and eta across feature rank deciles | Recompute the same statistic for every surrogate. The reported signed Spearman effect is descriptive; `serial_inference.statistic` records the actual omnibus statistic. No scalar lag-1 shape correction is used. |
| Serial missingness | TTS of an observed missing indicator versus the comparator; centred AUC or V | The indicator is complete even when the measured feature is missing. Gaps in the comparator are not compressed or imputed to manufacture a p-value. Evidence against MCAR does not distinguish MAR from MNAR. |
| Serial Pearson/Spearman pair p-values and intervals | Existing Bartlett lag-1 effective-size model and Fisher approximation | Explicitly labelled as a model approximation, validated on covered short-memory designs. This is not the TTS guarantee or a general correction for every dependence process. |
| Multiplicity | BH correction over the stated finite test family | Requires valid input p-values and appropriate dependence conditions (independence/PRDS). Automatic EDA does not establish those conditions. No unconditional FDR guarantee is made for arbitrary adaptive analyses. |
| Fitted distributions | Likelihood-based numerical candidates, ranked by AIC/BIC within their declared domains | Global optima and regular-model asymptotics are not certified for every free-location family. Candidate selection and fitting use the same data. CDF gaps are diagnostics; `ks_pvalue` is unavailable, and the unadjusted approximation is retained only as `diagnostic_pvalue`. |
| Row-order alert | Lag-1 autocorrelation of each numeric column in row order, normal white-noise reference; the alert needs abs(r1) >= 0.3 and p below alpha / (number of numeric columns tested) | Bonferroni over the columns bounds the chance that a table of independent rows raises it by alpha, under any dependence between columns. The white-noise reference is an approximation, measured at n >= 30 (see False alarms on clean data). |
| Normality | Four IID tests and an exploratory majority verdict | A non-rejection does not prove normality. The vote is not itself a calibrated combined alpha-level test. |
| PCA, factors, reliability | Descriptive rotations/loadings and model-based diagnostics; parallel analysis against simulated noise | Bartlett's chi-square reference assumes an adequate IID multivariate-normal model. Factor-count simulations cover specified latent structures, not every possible factor model. Alpha is not unidimensionality or validity. |
| ADF/KPSS | Finite-sample critical surfaces and asymptotic stationarity diagnostics under their assumptions | They do not certify strict stationarity. Lag/bandwidth choices and limited p-value tables remain part of the model; bounded KPSS p-values are flagged. |
| Trend | Mann-Kendall with an estimated short-memory variance-inflation model and Sen slope | `inference_status` identifies the model approximation; long-memory calibration is not guaranteed. A detected trend is not a causal explanation. |
| Outliers and preparation | Exploratory policies and suggested transformations, not automatic data correction | Thresholds are heuristics, not proof of measurement error. Their false-alarm rates on clean tables are measured and listed below; a heavy or long tail raises them by design. Train-only fitting is mandatory for predictive use. Adaptive category cuts are selected using one label-stratified random half and confirmed using independent rows with Welch tests at alpha/7 across at most seven split nodes; the advertised familywise bound is conditional on independent IID rows and a fixed target family, not arbitrary dependence or downstream model validity. |

## False alarms on clean data

`tests/validation/test_null_alerts.py` profiles 300 seeded clean tables per size (n = 30, 200, 5,000) with
`see`. Each table has independent columns (normal, Student t with 3 degrees of freedom, log-normal, a Poisson
count with many ties, categories of 4 and 3 levels whose smallest level is 5%), 10% of two columns missing
completely at random, and a binary target (30% positive) unrelated to everything. For each alert and each
test, it counts the share of tables (or of test runs) where the alert fires or the test rejects. The bound is
alpha + 3 binomial standard errors (0.088 for 300 tables, tighter for pooled test runs), at each size and
pooled. With about a hundred such checks, a test at exactly 5% crosses the bound for 300 tables by chance in
0.26% of runs, so some calibrated test crosses it in a sizeable share of runs. A check that crosses it is
confirmed on 900 more tables from the same seeded stream, and fails if the rate over the 1,200 tables exceeds
the bound for 1,200 (0.069). This lowers the chance-failure rate of a check from 0.26% to 0.02%. The power to
catch a test that really rejects at 8% goes from 0.290 to 0.287. A fast version runs in the ordinary suite
(`tests/test_null_alerts.py`).

Tests at alpha = 0.05 and the alerts they decide (share of tables, n = 30 / 200 / 5,000):

| Test or alert | Family control | False-alarm rate |
|---|---|---|
| Pair tests (Pearson, Spearman, chi-square V, Kruskal-Wallis eta), any pair significant | BH over the pairs | 0.043 / 0.057 / 0.030 |
| Target tests, any significant | BH over the features | 0.050 / 0.047 / 0.057 |
| Missing indicator against the other columns, any significant | BH over the tests | 0.032 / 0.060 / 0.030 (n = 30: 93 tables with enough gaps) |
| Missing indicator against the target, any significant | BH over the tests | 0.011 / 0.067 / 0.070 (the 2x2 chi-square alone over 4,000 tables at n = 5,000: 0.050; the excess is simulation noise) |
| "rows are ordered" (medium) | Bonferroni over the numeric columns | 0.047 / 0.003 / 0.000 (before: 0.177 at n = 30, one 5% test per column) |
| Target leakage (high or medium) | BH over the target tests | 0.000 / 0.000 / 0.000 (2 positive rows in 30: 0.037, before 0.068) |
| "PCA recommended" | Bartlett at alpha, then KMO and parallel analysis | 0.023 / 0.027 / 0.023 |
| Normality vote on the normal column | none (majority of four tests) | 0.053 / 0.070 / 0.053 |

Raw p-values of each test, pooled over the runs, stay within the bound at every size (for example chi-square V
between the sparse categories at n = 30: 0.067 over 900 pairs; Kruskal-Wallis with a 5% group at n = 30: 0.038;
the four normality tests: 0.017 to 0.073 over 300 tables; lag-1 white noise per column: 0.044 to 0.050).
The normality vote stays near alpha on normal data, but that is a measurement on this design, not a property
of the rule.

Heuristic alerts have no nominal level. Share of clean tables where they fire (n = 30 / 200 / 5,000):

| Alert | Rate | Reading |
|---|---|---|
| >= 5% outliers by the 1.5xIQR rule, per column | normal 0.13 / 0 / 0; count 0.11 / 0.04 / 0; Student t3 0.61 / 0.69 / 0.92; log-normal 0.73 / 0.97 / 1 | At n = 30, 2 points already make 5%. Heavy and long tails exceed 5% by nature: a description of the tail, not of errors. |
| Heavily skewed (abs(skewness) > 2), per column | log-normal 0.57 / 0.97 / 1; Student t3 0.16 / 0.16 / 0.24 | Correct for the log-normal. Student t3 has no third moment: its sample skewness never settles. |
| Rows that are outliers on several columns at once | 0 / 0.99 / 1 | Not calibrated: Yeo-Johnson does not shorten symmetric heavy tails, so the chi-square 99.9% cutoff is exceeded by genuine extremes. |
| Values on two scales (medium) | 0 / 0.003 / 0 (before: 0.087 at n = 200) | Needs at least 5 values on each scale and an empty stretch of a factor 2 between them. |
| Missing share >= 20% (medium) | 0.10 / 0 / 0 | 10% missing completely at random reaches 20% of 30 rows by chance; the alert describes the sample. |
| Imbalanced category (>= 90% one level) | 0.04 / 0 / 0 | Category whose top level is 80%; describes the sample. |
| Feature selection keeps at least one of the 6 noise features | 0.09 / 0.10 / 0.10 | A vote of heuristic methods against shuffled shadows; no familywise level is claimed. |
| Any medium alert | 0.15 / 0.07 / 0.07 | No high-severity alert fired on any clean table. |

## Leakage and final evaluation

A high association raises a provenance warning and does not automatically remove a predictor. The warning also needs the association to be significant in its BH family (or a p-value that is unavailable, as for serial rows): a separation that chance explains is not evidence of a leak.
`exclude_features` names predictors known to be unavailable at prediction time. By default, observed
exact affine or low-cardinality bijective target aliases are quarantined; this is an explicit precaution,
not proof of temporal provenance. `exclude_target_aliases=False` allows a caller with established
pre-outcome availability to override that precaution. Near-deterministic legitimate signals are retained.
All automatic screening and alias decisions use training rows only.

The 80/10/10 training/voting/final-test partitions are chosen without target values, with whole-date
cuts for temporal tables. All votes and tuning precede the final test. A predefined model is refitted
on the frozen kept subset using development rows and is scored once on unused final outcomes.
An empty subset uses a training-prior baseline; undefined metrics and impossible splits are unavailable.
The final test evaluates the adaptive chain's outcome; it does not make every inner screening decision
fully nested, or make temporal rows IID. Reusing the final score to change the analysis breaks this separation.

## Evidence and reference implementations

- Tests compare coefficients, critical surfaces, order-statistic coverage and new TTS statistics with
  SciPy, statsmodels or independent literal implementations.
- Simulation inputs have specified nulls/alternatives, fixed seeds and recorded acceptance bounds.
- `tests/validation/test_null_alerts.py` measures the false-alarm rate of every alert and test on clean tables, and the power of the alerts it changed (row order, scale mix, leakage).
  New release designs use two independent seed streams. Replaying earlier fixed benchmarks checks
  reproducibility; it is not counted as new independent Monte Carlo evidence.
- Public datasets retain immutable source revisions and hashes in `validation-v12-data.json`.
- CI executes complete ordinary suites twice across Python/OS combinations, the declared dependency
  floors, two statistical streams, and fresh wheel/sdist installations. Actual run results, not workflow
  definitions, determine which combinations may be reported as verified.
- Historical records remain historical. The release candidate is not published or merged by these checks.

References: [SciPy statistical functions](https://docs.scipy.org/doc/scipy/reference/stats.html),
[SciPy fitted-model goodness of fit](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.goodness_of_fit.html),
[Yuan & Shou (2024)](https://doi.org/10.1371/journal.pbio.3002758),
[Harris (2020)](https://arxiv.org/abs/2012.06862).
