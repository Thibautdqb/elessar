"""Shared helpers of the validation suite."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from elessar.types import NUMERIC_TYPES


def upper(rate: float, n: int, z: float = 3.0) -> float:
    """``rate`` plus ``z`` binomial standard errors: what a correct procedure stays under in ``n`` trials."""
    return rate + z * np.sqrt(rate * (1 - rate) / n)


def lower(rate: float, n: int, z: float = 3.0) -> float:
    return rate - z * np.sqrt(rate * (1 - rate) / n)


def factor_data(rng: np.random.Generator, k: int, per: int, n: int, loading: tuple[float, float] = (0.45, 0.8),
                factor_r: float = 0.0, junk: int = 0) -> pd.DataFrame:
    """Items driven by ``k`` latent factors (``per`` items each), plus ``junk`` items that load on nothing."""
    lam = rng.uniform(*loading, k * per)
    phi = np.full((k, k), factor_r) + (1 - factor_r) * np.eye(k)
    f = rng.multivariate_normal(np.zeros(k), phi, n)
    load = np.zeros((k * per, k))
    for j in range(k):
        load[j * per:(j + 1) * per, j] = lam[j * per:(j + 1) * per]
    x = f @ load.T + rng.normal(size=(n, k * per)) * np.sqrt(1 - lam**2)
    if junk:
        x = np.column_stack([x, rng.normal(size=(n, junk))])
    return pd.DataFrame(x, columns=[f"item{i}" for i in range(x.shape[1])])


NULL_SIZES = (30, 200, 5_000)
ALERT_EVENTS = ("alert: ", "column alert: ")


def null_table(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """A clean table where nothing is wrong: independent columns, MCAR gaps, a target unrelated to every column.

    Normal, Student t with 3 degrees of freedom, log-normal, a Poisson count with many ties, two unbalanced
    categories (smallest levels 5%), and a binary target (30% positives). 10% of ``normal`` and of ``group``
    are missing completely at random, so the missingness tests also run under their null.
    """
    df = pd.DataFrame({
        "normal": rng.normal(50, 10, n), "student_t3": rng.standard_t(3, n), "lognormal": rng.lognormal(0, 1, n),
        "count": rng.poisson(3, n), "colour": rng.choice(["red", "blue", "green", "white"], n, p=[.6, .25, .1, .05]),
        "group": rng.choice(["a", "b", "c"], n, p=[.8, .15, .05]), "y": rng.choice([0, 1], n, p=[.7, .3]),
    })
    df.loc[rng.random(n) < 0.1, "normal"] = np.nan
    df.loc[rng.random(n) < 0.1, "group"] = np.nan
    return df


def alert_key(a: dict) -> str:
    """A stable name for an alert: its ``kind``, else the first words of its message without the numbers."""
    if a.get("kind"):
        return str(a["kind"])
    return " ".join(re.sub(r"[-+]?\d[\d.,]*%?", "#", a["message"]).split()[:3])


def _rejections(frame: pd.DataFrame | None, by: str, alpha: float, prefix: str) -> dict[str, tuple[int, int]]:
    """Raw rejections per test of a result table, and whether any test of the family is significant after BH."""
    out: dict[str, tuple[int, int]] = {}
    if frame is None or frame.empty:
        return out
    ok = frame[np.isfinite(frame["p_value"].astype(float))]
    for name, rows in ok.groupby(by):
        out[f"{prefix} {name} (raw p)"] = (int((rows["p_value"] < alpha).sum()), len(rows))
    out[f"{prefix}: any after BH"] = (int(frame["significant"].astype(bool).any()), 1)
    return out


def null_events(v: object, alpha: float = 0.05) -> dict[str, tuple[int, int]]:
    """``{event: (fired, trials)}`` for one profile: every alert kind, and every test with its raw and family level.

    Alerts count once per table, column alerts once per column. Tests count once per test run (a table has
    several pairs) for the raw p-value, and once per table for the family decision.
    """
    events: dict[str, tuple[int, int]] = {}
    for key in {alert_key(a) for a in v.alerts}:
        events[f"alert: {key}"] = (1, 1)
    for severity in ("high", "medium"):
        events[f"any {severity} alert"] = (int(any(a["severity"] == severity for a in v.alerts)), 1)
    for col, d in v.columns.items():
        for key in {alert_key(a) for a in d.get("alerts", [])}:
            events[f"column alert: {key} on {col}"] = (1, 1)
    corr = v.correlations
    events.update(_rejections(corr.get("pairs"), "method", alpha, "pair"))
    events.update(_rejections(corr.get("target"), "method", alpha, "target"))
    events.update(_rejections(corr.get("missing_target"), "test", alpha, "missing vs target"))
    events.update(_rejections(corr.get("missingness"), "test", alpha, "missingness"))
    norm = (v.columns["normal"].get("distribution") or {}).get("normality") or {}
    for test in ("shapiro", "dagostino", "jarque_bera", "anderson"):
        if norm.get(f"{test}_p") is not None:
            events[f"normality {test} on the normal column (raw p)"] = (int(norm[f"{test}_p"] < alpha), 1)
    if norm.get("verdict") in ("normal", "not normal"):
        events["normality vote on the normal column"] = (int(norm["verdict"] == "not normal"), 1)
    lag = [d["stats"].get("autocorr_lag1_p") for d in v.columns.values() if d.get("semantic_type") in NUMERIC_TYPES]
    lag = [p for p in lag if p is not None]
    if lag:
        events["lag-1 white noise per column (raw p)"] = (sum(p < alpha for p in lag), len(lag))
    pca = v.multivariate.get("pca") or {}
    if pca.get("bartlett_p") is not None:
        events["PCA Bartlett sphericity (raw p)"] = (int(pca["bartlett_p"] < alpha), 1)
    sel = v.selection or {}
    if "keep" in sel:
        events["selection keeps a feature"] = (int(bool(sel["keep"])), 1)
    return events


def null_profile(item: tuple[int, int, int]) -> dict[str, tuple[int, int]]:
    """Events of one seeded clean table ``(seed, n, replication)``: module level, so worker processes can run it."""
    import warnings

    from elessar import StoneConfig, see

    seed, n, r = item
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # small samples make SciPy warn (ties, small groups): the rates are the point
        v = see(null_table(np.random.default_rng([seed, n, r]), n), target="y", plots=False, verbose=False,
                config=StoneConfig(n_jobs=1))
    return null_events(v)


def null_rates(seed: int, sizes: tuple[int, ...], runs: int, start: int = 0) -> dict[int, dict[str, tuple[int, int]]]:
    """``{n: {event: (fired, trials)}}`` over ``runs`` clean tables per size, on every core where forking is safe.

    The tables are replications ``start`` to ``start + runs - 1`` of the seeded stream, so a later call with
    ``start`` past the first ``runs`` draws fresh tables that extend the same stream.
    """
    import os

    from elessar.parallel import TaskError, run_tasks

    items = [(seed, n, r) for n in sizes for r in range(start, start + runs)]
    results = run_tasks(null_profile, items, os.cpu_count() or 1)
    failed = [res.error for res in results if isinstance(res, TaskError)]
    assert not failed, failed[:3]
    out: dict[int, dict[str, tuple[int, int]]] = {n: {} for n in sizes}
    for (_, n, _), events in zip(items, results):
        for key, (fired, trials) in events.items():
            f, t = out[n].get(key, (0, 0))
            out[n][key] = (f + fired, t + trials)
    for n in sizes:  # an alert absent from a table did not fire there: one trial per table (tests count their runs)
        out[n] = {k: (f, runs if k.startswith(ALERT_EVENTS) else t) for k, (f, t) in out[n].items()}
    return out


def merge_rates(a: dict[int, dict[str, tuple[int, int]]], b: dict[int, dict[str, tuple[int, int]]],
                runs: dict[int, int]) -> dict[int, dict[str, tuple[int, int]]]:
    """Two ``null_rates`` results on disjoint tables added together; ``runs`` is the total of tables per size."""
    out = {n: dict(events) for n, events in a.items()}
    for n, events in b.items():
        for key, (fired, trials) in events.items():
            f, t = out.setdefault(n, {}).get(key, (0, 0))
            out[n][key] = (f + fired, t + trials)
    for n in b:  # an alert seen in only one of the two runs still had one trial per table in both
        out[n] = {k: (f, runs[n] if k.startswith(ALERT_EVENTS) else t) for k, (f, t) in out[n].items()}
    return out
