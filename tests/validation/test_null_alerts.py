"""False alarms on clean data: how often each alert fires and each test rejects when nothing is wrong.

300 seeded clean tables per size (n = 30, 200, 5,000; ``sim.null_table``: independent normal, Student t3,
log-normal, Poisson count with many ties, two unbalanced categories, MCAR gaps, a binary target unrelated to
everything) are profiled by ``see``. Every test at level alpha, and every alert decided by one, must reject in at
most ``alpha`` of its runs plus 3 binomial standard errors, at each size and pooled over the sizes. Heuristic
alerts have no nominal level: their rates are recorded (docs/SCIENTIFIC_CONTRACT.md lists them), and the
heuristics fixed after this audit are held to the bound they now meet.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from elessar import StoneConfig
from elessar.correlations import target_associations
from elessar.preparation import magnitude_mix
from elessar.quality import correlation_alerts, row_order_alert
from elessar.stats import _autocorr

from .sim import NULL_SIZES, merge_rates, null_rates, upper

pytestmark = pytest.mark.validation
CFG = StoneConfig()
STREAM = int(os.environ.get("ELESSAR_VALIDATION_SEED_OFFSET", "0"))
RUNS = 300
CONFIRM = 3 * RUNS  # fresh tables drawn only for a size where a test crosses its bound

# alerts raised only when a test of the family rejects at alpha (after its multiplicity correction)
TEST_ALERTS = {
    "alert: rows are ordered": "Bonferroni over the numeric columns",
    "alert: pca": "Bartlett sphericity at alpha, then KMO and parallel analysis",
    "alert: factor": "KMO and Bartlett sphericity at alpha",
    "alert: missingness depends on": "BH over the missing-indicator tests",
    "alert: missing values are": "BH over the missing-indicator tests",
    "alert: missingness is informative": "BH over the missing-indicator tests against the target",
    "alert: leakage": "BH over the target tests (and over the missing-indicator tests against the target)",
}
FAMILIES = ("pair: any after BH", "target: any after BH", "missingness: any after BH",
            "missing vs target: any after BH", "normality vote on the normal column")


@pytest.fixture(scope="module")
def rates() -> dict[int, dict[str, tuple[int, int]]]:
    return null_rates(4_000 + STREAM, NULL_SIZES, RUNS)


def _pooled(rates: dict[int, dict[str, tuple[int, int]]], key: str) -> tuple[int, int]:
    return sum(rates[n].get(key, (0, 0))[0] for n in rates), sum(rates[n].get(key, (0, 0))[1] for n in rates)


def _missingness_alerts(by_n: dict[str, tuple[int, int]], runs: int) -> tuple[int, int]:
    """One column or several: the two wordings of the same alert, never both in one table."""
    fired = sum(by_n.get(k, (0, 0))[0] for k in ("alert: missingness depends on", "alert: missing values are"))
    return fired, runs


def _checks(rates: dict[int, dict[str, tuple[int, int]]], keys: list[str],
            runs: dict[int, int]) -> list[tuple[str, int | str, int, int]]:
    """``(test, n, fired, trials)`` for every test and family at each size and pooled, and the missingness alert."""
    out = []
    for key in keys:
        for n in (*NULL_SIZES, "pooled"):
            fired, trials = _pooled(rates, key) if n == "pooled" else rates[n].get(key, (0, 0))
            if trials:
                out.append((key, n, fired, trials))
    for n in NULL_SIZES:
        out.append(("non-random missingness alert", n, *_missingness_alerts(rates[n], runs[n])))
    return out


def test_tests_reject_at_most_alpha_on_clean_data(rates, record) -> None:  # noqa: ANN001
    """Raw p-values of every test, and the family decisions (BH, Bonferroni), on data where every null holds.

    About a hundred checks are made, each against alpha + 3 binomial standard errors. At alpha = 0.05 and 300
    tables that bound is 26.3 rejections, and a test at exactly 5% reaches 27 with probability 0.26%, so one
    calibrated test or another crosses it in a sizeable share of runs (Anderson-Darling at n = 5,000, 27 of
    300, on one seed stream; 4.8% over 20,000 direct draws). A check that crosses the bound is therefore
    confirmed: its size gets CONFIRM more tables from the same seeded stream, and it fails if the rate over
    all RUNS + CONFIRM tables exceeds the bound for that larger count (0.069 for 1,200 tables). The bound is
    not widened: a test at 8% whose first 300 tables cross it still fails in about 98% of confirmations.
    """
    alpha = CFG.alpha
    runs = dict.fromkeys(NULL_SIZES, RUNS)
    keys = sorted({k for n in rates for k in rates[n] if k.endswith("(raw p)") or k in FAMILIES or k in TEST_ALERTS})
    too_high = [c for c in _checks(rates, keys, runs) if c[2] / c[3] > upper(alpha, c[3])]
    first = list(too_high)
    if too_high:
        sizes = tuple(s for s in NULL_SIZES if any(n in (s, "pooled") for _, n, _, _ in too_high))
        runs.update(dict.fromkeys(sizes, RUNS + CONFIRM))
        rates = merge_rates(rates, null_rates(4_000 + STREAM, sizes, CONFIRM, start=RUNS), runs)
        flagged = {(key, n) for key, n, _, _ in too_high}
        too_high = [c for c in _checks(rates, keys, runs)
                    if (c[0], c[1]) in flagged and c[2] / c[3] > upper(alpha, c[3])]
    measured = {f"{key} | n={n}": {"rate": fired / trials, "trials": trials}
                for key, n, fired, trials in _checks(rates, keys, runs)}
    record(runs_per_size=runs, sizes=list(NULL_SIZES), alpha=alpha, bound="alpha + 3 binomial standard errors",
           confirmed=[list(c) for c in first], families=dict(TEST_ALERTS), rates=measured)
    assert not too_high, too_high


def test_row_order_alert_is_calibrated_at_small_n(rates, record) -> None:  # noqa: ANN001
    """Before the Bonferroni correction one lag-1 test per numeric column fired the alert on 17.7% of clean tables
    of 30 rows (53 of 300): each test held its 5%, the family did not."""
    by_n = {n: rates[n].get("alert: rows are ordered", (0, RUNS))[0] / RUNS for n in NULL_SIZES}
    record(runs_per_size=RUNS, rate_by_n=by_n, before_fix_n30=0.177)
    assert all(rate <= upper(CFG.alpha, RUNS) for rate in by_n.values())


def test_heuristic_alert_rates_on_clean_data(rates, record) -> None:  # noqa: ANN001
    """Heuristic alerts (outliers, skew, imbalance, missing share, multivariate outliers, scale mix...) are
    descriptions of the sample or rules of thumb: their false-alarm rates are measured and published.

    Bounds hold for the heuristics fixed after this audit: a mix of scales (medium) fired on 8.7% of clean tables
    of 200 rows, from the positive half of a Student t column (now at most 2%). No high-severity alert may fire on
    a clean table."""
    measured = {n: {k: f / t for k, (f, t) in sorted(rates[n].items()) if k.startswith(("alert: ", "column alert: ", "any ", "selection "))}
                for n in NULL_SIZES}
    record(runs_per_size=RUNS, rates={str(n): v for n, v in measured.items()})
    for n in NULL_SIZES:
        assert measured[n].get("alert: scale_mix", 0) <= upper(0.02, RUNS)
        assert measured[n].get("any high alert", 0) <= upper(0.005, RUNS)


def _ar1(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    x = np.empty(n)
    x[0] = rng.normal() / np.sqrt(1 - phi**2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal()
    return x


@pytest.mark.parametrize("n", [30, 50, 200])
def test_row_order_alert_power(n: int, record) -> None:  # noqa: ANN001
    """Five numeric columns, one AR(1) with phi = 0.5 in row order (a time series or a file sorted by time),
    four independent: the alert still finds the ordered column after the Bonferroni correction."""
    rng = np.random.default_rng(4_100 + n + STREAM)
    runs, found = 2_000, 0
    for _ in range(runs):
        cols = [_ar1(rng, n, 0.5)] + [rng.normal(size=n) for _ in range(4)]
        details = {f"x{i}": {"semantic_type": "numeric_continuous",
                             "stats": dict(zip(("autocorr_lag1", "autocorr_lag1_p"), _autocorr(c)))}
                   for i, c in enumerate(cols)}
        found += bool(row_order_alert(details, CFG))
    record(n=n, runs=runs, phi=0.5, columns=5, detection=found / runs)
    assert found / runs > {30: 0.25, 50: 0.6, 200: 0.99}[n]


@pytest.mark.parametrize("shape", ["normal", "student t3", "uniform", "half-normal", "exponential", "percent uniform"])
def test_scale_mix_false_alarms_on_one_population(shape: str, record) -> None:  # noqa: ANN001
    """One population whose density reaches zero is not two scales."""
    rng = np.random.default_rng(4_200 + len(shape) + STREAM)
    draw = {"normal": lambda n: rng.normal(size=n), "student t3": lambda n: rng.standard_t(3, n),
            "uniform": lambda n: rng.uniform(size=n), "half-normal": lambda n: np.abs(rng.normal(size=n)),
            "exponential": lambda n: rng.exponential(size=n), "percent uniform": lambda n: rng.uniform(0, 100, n)}[shape]
    runs, rate = 400, {}
    for n in (100, 200, 1_000, 5_000):
        rate[n] = np.mean([magnitude_mix(pd.Series(draw(n))) is not None for _ in range(runs)])
    record(shape=shape, runs=runs, rate_by_n=rate)
    assert all(r <= upper(0.02, runs) for r in rate.values())


@pytest.mark.parametrize("mix", ["g and kg", "fraction and percent", "cm and m", "log-normal x1000", "wide log-normal x100"])
def test_scale_mix_power(mix: str, record) -> None:  # noqa: ANN001
    """300 values on one scale, 10 to 60 on the other: two scales separated by an empty stretch are found."""
    rng = np.random.default_rng(4_300 + len(mix) + STREAM)
    make = {"g and kg": lambda k: np.r_[rng.normal(70, 8, 300), rng.normal(70_000, 8_000, k)],
            "fraction and percent": lambda k: np.r_[rng.beta(5, 5, 300), 100 * rng.beta(5, 5, k)],
            "cm and m": lambda k: np.r_[rng.normal(170, 10, 300), rng.normal(1.7, 0.1, k)],
            "log-normal x1000": lambda k: np.r_[rng.lognormal(4, 0.3, 300), 1000 * rng.lognormal(4, 0.3, k)],
            "wide log-normal x100": lambda k: np.r_[rng.lognormal(4, 0.8, 300), 100 * rng.lognormal(4, 0.8, k)]}[mix]
    runs, rate = 200, {}
    for k in (10, 30, 60):
        rate[k] = np.mean([magnitude_mix(pd.Series(make(k))) is not None for _ in range(runs)])
    record(mix=mix, runs=runs, detection_by_values_on_second_scale=rate)
    if mix == "wide log-normal x100":  # the two scales overlap in their tails: no empty stretch, often not found
        assert all(r > 0.3 for r in rate.values())
    else:
        assert all(r > 0.98 for r in rate.values())


def _leakage_alerts(df: pd.DataFrame) -> list[dict]:
    types = {c: "numeric_continuous" for c in df if c != "y"} | {"y": "boolean"}
    return [a for a in correlation_alerts({"target": target_associations(df, "y", types, CFG)}, "y", CFG)
            if a.get("kind") == "leakage"]


def test_leakage_alert_needs_evidence_with_few_positives(record) -> None:  # noqa: ANN001
    """30 rows, 2 positive, 4 noise features: a noise feature separated the target with AUC >= 0.95 and raised a
    leakage alert in 6.8% of these tables, chance alone explaining most of them. The alert now also needs the
    BH-adjusted test to reject (3.7%)."""
    rng = np.random.default_rng(4_400 + STREAM)
    runs, fired = 1_000, 0
    for _ in range(runs):
        df = pd.DataFrame(rng.normal(size=(30, 4)), columns=[f"x{i}" for i in range(4)])
        df["y"] = 0
        df.loc[rng.choice(30, 2, replace=False), "y"] = 1
        fired += bool(_leakage_alerts(df))
    record(runs=runs, rows=30, positives=2, features=4, leakage_alert_rate=fired / runs)
    assert fired / runs <= upper(CFG.alpha, runs)


def test_leakage_alert_power(record) -> None:  # noqa: ANN001
    """200 rows, 30% positive: a feature that separates the target with AUC about 0.97 still raises the warning."""
    rng = np.random.default_rng(4_500 + STREAM)
    runs, fired = 300, 0
    for _ in range(runs):
        y = (rng.random(200) < 0.3).astype(int)
        df = pd.DataFrame(rng.normal(size=(200, 3)), columns=["x0", "x1", "x2"])
        df["leak"] = 2.7 * y + rng.normal(size=200)
        df["y"] = y
        fired += any(a["severity"] in ("medium", "high") for a in _leakage_alerts(df))
    record(runs=runs, rows=200, auc="about 0.97", detection=fired / runs)
    assert fired / runs > 0.9
