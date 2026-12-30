"""Feature selection models (L1/L2 logistic, lasso path) on every supported scikit-learn API."""
import warnings

import numpy as np
import pytest
import sklearn.linear_model

from elessar import selection
from elessar.selection import _logistic, _logistic_api, _logistic_c, _logistic_grid


def _data(n_classes: int, n: int = 1_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Three signal columns then five noise columns, standardised."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 8))
    eta = 1.5 * x[:, 0] - 1.0 * x[:, 1] + 0.7 * x[:, 2]
    if n_classes == 2:
        y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    else:
        y = np.digitize(eta + rng.logistic(size=n), [-1.0, 1.0])
    return x, y


def _gradient(model, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Gradient of the summed log-loss with respect to the coefficients, one row per class row of ``coef_``."""
    if model.coef_.shape[0] == 1:
        p = model.predict_proba(x)[:, 1]
        return -(x.T @ (y - p))[None, :]
    onehot = (y[:, None] == model.classes_[None, :]).astype(float)
    return -(x.T @ (onehot - model.predict_proba(x))).T


@pytest.mark.parametrize("n_classes", [2, 3])
def test_l1_logistic_zeroes_noise_and_keeps_signal(n_classes):
    x, y = _data(n_classes)
    model = _logistic(0.02, l1=True, binary=n_classes == 2, max_iter=5_000, tol=1e-8, random_state=0).fit(x, y)
    coef = np.abs(np.atleast_2d(model.coef_)).sum(axis=0)
    assert (coef[:3] > 0).all()
    assert (coef[3:] == 0).sum() >= 3  # exact zeros: an L1 model, not a shrunk L2 one


@pytest.mark.parametrize("n_classes", [2, 3])
def test_l1_logistic_strength_is_one_over_c(n_classes):
    # Optimality of C * sum(log-loss) + ||w||_1: C * |gradient| <= 1 on zero coefficients and
    # C * gradient = -sign(w) on the others. A strength scaled by the number of rows would miss by n.
    C = 0.02
    x, y = _data(n_classes)
    model = _logistic(C, l1=True, binary=n_classes == 2, max_iter=10_000, tol=1e-10, random_state=0).fit(x, y)
    w, g = np.atleast_2d(model.coef_), C * _gradient(model, x, y)
    assert (np.abs(g[w == 0]) <= 1 + 1e-3).all()
    np.testing.assert_allclose(g[w != 0], -np.sign(w[w != 0]), atol=2e-2)
    assert _logistic_c(model) == pytest.approx(C)


def test_l2_logistic_has_no_exact_zero():
    x, y = _data(2)
    model = _logistic(0.01, max_iter=1_000, random_state=0).fit(x, y)
    assert (model.coef_ != 0).all()
    assert _logistic_c(model) == pytest.approx(0.01)


def test_logistic_grid_keeps_the_order_of_c():
    cs = np.logspace(-4, 4, 6)
    (name, values), = _logistic_grid(cs).items()
    got = 1 / np.array(values) if name == "model__alpha" else np.array(values)
    np.testing.assert_allclose(got, cs)  # same order: grid-search ties resolve to the same C


@pytest.mark.parametrize("l1,n_classes", [(True, 2), (True, 3), (False, 2)])
def test_installed_scikit_learn_raises_no_deprecation(l1, n_classes):
    x, y = _data(n_classes, n=300)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", DeprecationWarning)
        _logistic(0.1, l1=l1, binary=n_classes == 2, max_iter=2_000, random_state=0).fit(x, y)


class _Recorder:
    """Stands for LogisticRegression and keeps its keyword arguments."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs


@pytest.mark.parametrize("api,binary,expected", [
    ("penalty", True, {"C": 0.5, "penalty": "l1", "solver": "liblinear"}),
    ("penalty", False, {"C": 0.5, "penalty": "l1", "solver": "saga"}),
    ("l1_ratio", True, {"C": 0.5, "l1_ratio": 1.0, "solver": "liblinear"}),
    ("alpha", True, {"alpha": 2.0, "l1_ratio": 1.0, "solver": "newton-cd-gram"}),
    ("alpha", False, {"alpha": 2.0, "l1_ratio": 1.0, "solver": "saga"}),
])
def test_l1_arguments_for_each_api(monkeypatch, api, binary, expected):
    monkeypatch.setattr(selection, "_logistic_api", lambda: api)
    monkeypatch.setattr(sklearn.linear_model, "LogisticRegression", _Recorder)
    assert _logistic(0.5, l1=True, binary=binary).kwargs == expected


@pytest.mark.parametrize("api,expected", [
    ("penalty", {"C": 0.5, "penalty": "l2"}),
    ("l1_ratio", {"C": 0.5, "l1_ratio": 0.0}),
    ("alpha", {"alpha": 2.0, "l1_ratio": 0.0}),
])
def test_l2_arguments_for_each_api(monkeypatch, api, expected):
    monkeypatch.setattr(selection, "_logistic_api", lambda: api)
    monkeypatch.setattr(sklearn.linear_model, "LogisticRegression", _Recorder)
    assert _logistic(0.5).kwargs == expected


@pytest.mark.parametrize("signature,expected", [
    ("penalty='l2', *, dual=False, tol=0.0001, C=1.0, l1_ratio=None", "penalty"),
    ("penalty='deprecated', *, C=1.0, l1_ratio=0.0", "l1_ratio"),
    ("*, alpha=1.0, C='deprecated', l1_ratio=0.0", "alpha"),
])
def test_logistic_api_from_signature(monkeypatch, signature, expected):
    namespace: dict = {}
    exec(f"class Fake:\n    def __init__(self, {signature}):\n        pass", namespace)
    monkeypatch.setattr(sklearn.linear_model, "LogisticRegression", namespace["Fake"])
    assert _logistic_api() == expected


def test_lasso_path_raises_no_deprecation():
    x, _ = _data(2, n=300)
    y = x[:, 0] - 0.5 * x[:, 1] + np.random.default_rng(1).standard_normal(300)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        path = selection._lasso_path(x, y, [f"x{i}" for i in range(8)], [f"x{i}" for i in range(8)])
    assert len(path) == 60 and {"x0", "x1"} <= set(path.columns)


@pytest.mark.parametrize("signature,expected", [
    ("X, y, *, eps=0.001, n_alphas=100, alphas=None", "n_alphas"),
    ("X, y, *, eps=0.001, n_alphas='deprecated', alphas='warn'", "alphas"),
    ("X, y, *, eps=0.001, alphas=100", "alphas"),
])
def test_lasso_path_count_argument(monkeypatch, signature, expected):
    seen = {}
    namespace: dict = {"np": np, "seen": seen}
    exec(f"def fake({signature}, **kwargs):\n    seen.update(locals())\n"
         "    return np.ones(3), np.ones((X.shape[1], 3)), None", namespace)
    seen.clear()
    monkeypatch.setattr(sklearn.linear_model, "lasso_path", namespace["fake"])
    selection._lasso_path(np.eye(3), np.arange(3.0), ["a", "b", "c"], ["a", "b", "c"])
    assert seen.get(expected) == 60
