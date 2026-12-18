"""Comparable predictive distributions. A model sees completed years and a mileage scenario."""

from hashlib import sha256
import numpy as np
from .bayes import fit
from .context import context
from .dynamic import predict
from .data import K, require
from .distribution import Prediction, gamma_predict, mix

DYNAMICS = ("fixed", "slow", "fast", "diffuse")
PRIORS = ("wide", "tight", "loose", "low", "high")
BASIC = ("pooled", "year", "direct", "wide", "one", "tight", "loose", "low", "high")
REGRESSION = ("intercept", "inventory", "roads", "history", "recent", "trend")
PILOT = (*BASIC, *DYNAMICS, *REGRESSION)
COLD = (
    "pooled",
    "wide",
    "tight",
    "loose",
    "low",
    "high",
    "intercept",
    "inventory",
    "roads",
    "recent",
)


def forecast(h, future, methods=PILOT, horizon=2):
    f = {}
    n = len(h.codes)
    require(
        np.all(np.isfinite(future) & (future > 0)) and future.shape == (n,), "Exposure forecast"
    )
    s, e = h.totals(5)
    if "pooled" in methods:
        f["pooled"] = gamma_predict(s.sum() + 0.5, e.sum(), future)
    if "year" in methods:
        f["year"] = gamma_predict(h.y[-1] + 0.5, h.e[-1], future)
    if "direct" in methods:
        f["direct"] = gamma_predict(s + 0.5, e, future)
    for name in methods:
        if name in PRIORS or name == "one":
            a, b, prior = (h.y[-1], h.e[-1], "wide") if name == "one" else (s, e, name)
            post = fit(a, b, prior)
            f[name] = Prediction(*post.predict(a, b, future, kmax=K))
        elif name in REGRESSION:
            w = 5 if name in ("recent", "history") else None
            level = "slope" if name == "trend" else "weighted"
            a, b, x, _ = context(
                h,
                future,
                np.ones(n, bool),
                window=w,
                extra=name == "history",
                level=level,
                feature_set=name if name in ("intercept", "inventory") else "full",
                horizon=horizon,
            )
            f[name] = gamma_predict(a, b, x)
        elif name in DYNAMICS:
            f[name] = Prediction(*predict(h.y, h.e, future, name, horizon, K))
    require(set(f) == set(methods), "Unknown model")
    return {name: f[name] for name in methods}


def fold_indices(codes):
    """Static, balanced and independent of event frequency."""
    order = sorted(
        range(len(codes)), key=lambda i: sha256(("holdout/" + codes[i]).encode()).digest()
    )
    return np.argsort(order) % 5


def cold(h, future, methods=COLD, folds=None):
    """Five area folds, or a user-supplied assignment, withholding every event per held area."""
    n = len(h.codes)
    if folds is None:
        folds = fold_indices(h.codes)
    folds = np.asarray(folds)
    require(
        future.shape == (n,) and np.all(np.isfinite(future) & (future > 0)),
        "Invalid mileage forecast",
    )
    require(
        set(methods) <= set(COLD)
        and folds.shape == (n,)
        and folds.dtype.kind in "iu"
        and len(set(folds)) >= 2,
        "Invalid area experiment",
    )
    seen = np.zeros(n, int)

    def blank():
        return (np.full(n, np.nan), np.full(n, np.nan), np.full((n, K + 1), np.nan))

    output = {key: blank() for key in methods}
    for index in sorted(set(folds)):
        train = folds != index
        held = ~train
        seen[held] += 1
        s = h.y[-5:, train].sum(0)
        t = h.e[-5:, train].sum(0)
        x = future[held]
        zero = np.zeros(len(x), int)
        for name in methods:
            if name == "pooled":
                pred = gamma_predict(0.5 + s.sum(), t.sum(), x)
            elif name in PRIORS:
                pred = Prediction(*fit(s, t, name).predict(zero, zero, x, kmax=K))
            else:
                a, b, f, _ = context(
                    h,
                    future,
                    train,
                    window=5 if name == "recent" else None,
                    feature_set=name if name in ("intercept", "inventory") else "full",
                )
                pred = gamma_predict(a[held], b[held], f[held])
            for out, v in zip(output[name], (pred.mean, pred.var, pred.pmf)):
                out[held] = v
    require(np.all(seen == 1), "Each area must be held out once")
    return {name: Prediction(*value) for name, value in output.items()}
