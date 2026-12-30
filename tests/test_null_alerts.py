"""Fast false-alarm checks on clean data (the full audit is tests/validation/test_null_alerts.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from validation.sim import null_profile, null_table, upper

from elessar import StoneConfig
from elessar.correlations import target_associations
from elessar.preparation import magnitude_mix
from elessar.quality import correlation_alerts, row_order_alert
from elessar.stats import _autocorr

CFG = StoneConfig()


def test_row_order_alert_holds_alpha_over_the_columns() -> None:
    """Four independent numeric columns of 30 rows: one lag-1 test per column at 5% raised the alert in 18% of
    tables; Bonferroni over the columns keeps it under 5%. An AR(1) column (phi 0.8) is still found."""
    rng = np.random.default_rng(1)

    def details(cols: list[np.ndarray]) -> dict:
        return {f"x{i}": {"semantic_type": "numeric_continuous",
                          "stats": dict(zip(("autocorr_lag1", "autocorr_lag1_p"), _autocorr(c)))}
                for i, c in enumerate(cols)}

    runs = 2_000
    fired = sum(bool(row_order_alert(details([rng.standard_t(3, 30) for _ in range(4)]), CFG)) for _ in range(runs))
    assert fired / runs <= upper(CFG.alpha, runs)
    walk = np.empty(100)
    walk[0] = 0.0
    for i in range(1, 100):
        walk[i] = 0.8 * walk[i - 1] + rng.normal()
    alerts = row_order_alert(details([walk] + [rng.normal(size=100) for _ in range(3)]), CFG)
    assert alerts and "x0" in alerts[0]["message"]


def test_scale_mix_ignores_one_population_reaching_zero() -> None:
    """The positive half of a normal column, or a half-normal column, is one scale; grams and kilograms are two."""
    rng = np.random.default_rng(2)
    runs = 100
    for draw in (lambda: rng.normal(size=1_000), lambda: np.abs(rng.normal(size=200))):
        rate = np.mean([magnitude_mix(pd.Series(draw())) is not None for _ in range(runs)])
        assert rate <= upper(0.02, runs)  # 17% and 18% before the empty-stretch rule
    mixed = pd.Series(np.r_[rng.normal(70, 8, 300), rng.normal(70_000, 8_000, 10)])
    assert magnitude_mix(mixed)["ratio"] == 1000


def test_leakage_alert_needs_a_significant_association() -> None:
    """2 positive rows in 30 and six noise features: one separates the target with AUC 0.98 by chance (BH-adjusted
    p 0.055) and is not reported as a leak; a real separation on 200 rows is."""
    rng = np.random.default_rng(4)

    def leak_alerts(df: pd.DataFrame) -> list[dict]:
        types = {c: "numeric_continuous" for c in df if c != "y"} | {"y": "boolean"}
        assoc = target_associations(df, "y", types, CFG)
        return [a for a in correlation_alerts({"target": assoc}, "y", CFG) if a.get("kind") == "leakage"]

    df = pd.DataFrame(rng.normal(size=(30, 6)), columns=[f"x{i}" for i in range(6)])
    df["y"] = 0
    df.loc[np.argsort(df["x0"].to_numpy())[[27, 29]], "y"] = 1  # the two positives rank 28th and 30th on x0
    assert not leak_alerts(df)
    y = (rng.random(200) < 0.3).astype(int)
    strong = pd.DataFrame({"x0": 3 * y + rng.normal(size=200), "x1": rng.normal(size=200), "y": y})
    assert leak_alerts(strong)


def test_profiles_of_clean_tables_raise_few_false_alarms() -> None:
    """A few clean tables through ``see``: raw p-values pooled over the tables stay near alpha, and no alert decided
    by a test fires in more than two tables of eight (alpha plus 3 binomial standard errors over 8 tables)."""
    events: dict[str, list[int]] = {}
    tables = [(9, n, r) for n in (30, 200) for r in range(4)]
    for item in tables:
        for key, (fired, trials) in null_profile(item).items():
            tot = events.setdefault(key, [0, 0])
            tot[0] += fired
            tot[1] += trials
    raw = {k: v for k, v in events.items() if k.endswith("(raw p)") and v[1] >= 30}
    assert raw, events
    assert all(f / t <= upper(CFG.alpha, t) for f, t in raw.values()), raw
    for key in ("alert: rows are ordered", "alert: scale_mix", "alert: leakage", "pair: any after BH",
                "target: any after BH", "any high alert"):
        assert events.get(key, [0])[0] / len(tables) <= upper(CFG.alpha, len(tables)), (key, events.get(key))


def test_null_table_follows_its_design() -> None:
    """The clean table is what the audit claims (fast, in the ordinary suite): 10% of ``normal`` and ``group``
    missing at random, 30% positive targets, smallest category levels of 5%, no association between columns."""
    n = 20_000
    df = null_table(np.random.default_rng(4_600), n)

    def se(p: float, rows: int = n) -> float:  # 3 binomial standard errors of a share
        return 3 * np.sqrt(p * (1 - p) / rows)

    for col in ("normal", "group"):
        assert abs(df[col].isna().mean() - 0.1) < se(0.1)
    assert df.drop(columns=["normal", "group"]).notna().all().all()
    assert abs(df["y"].mean() - 0.3) < se(0.3)
    for col, share in (("colour", 0.05), ("group", 0.05)):
        assert abs(df[col].value_counts(normalize=True).min() - share) < se(share, int(df[col].notna().sum()))
    codes = df.apply(lambda c: pd.factorize(c)[0] if c.dtype == object else c).rank()
    r = codes.corr().to_numpy()[np.triu_indices(df.shape[1], 1)]
    assert np.abs(r).max() < 4.5 / np.sqrt(n)  # 21 pairs of independent columns: rank correlations near 0
